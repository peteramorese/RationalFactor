"""Belief-conditioned RFF: adaptive input g, exact normalization and set propagation."""

import pytest
import torch

from rational_factor.models.basis_functions import SeparableGaussianBasis
from rational_factor.models.factor_forms import BeliefConditionedRFF, LinearFF
from rational_factor.models.parameters import (
    DenseMatrixParameters, FixedParameters, PositiveParameters, TrainableParameters,
)
from rational_factor.tools.set import Hyperrectangle


def _gaussians(means, *, trainable=False):
    means = torch.tensor(means, dtype=torch.float64).reshape(1, 1, -1)
    provider = (TrainableParameters(trainable_init_values=means)
                if trainable else FixedParameters(means))
    return SeparableGaussianBasis(
        provider,
        PositiveParameters(fixed_values=torch.full_like(means, 0.7)),
    )


def _setup(*, trainable=False):
    # Input and output g have different basis parameters; psi has a different count.
    phi_in = _gaussians([-.8, 1.1], trainable=trainable)
    phi_out = _gaussians([-.3, 1.8], trainable=trainable)
    psi_in = _gaussians([-1.4, 0., 1.2])
    psi_out = _gaussians([-1., .4, 1.7], trainable=trainable)
    a_in = (PositiveParameters(trainable_init_values=torch.tensor([[.3, .1]], dtype=torch.float64))
            if trainable else FixedParameters(torch.tensor([[.3, .1]], dtype=torch.float64)))
    a_out = (PositiveParameters(trainable_init_values=torch.tensor([[.2, .7]], dtype=torch.float64))
             if trainable else FixedParameters(torch.tensor([[.2, .7]], dtype=torch.float64)))
    b_raw = torch.tensor([[[.6, .1, .3], [.15, .25, .65]]], dtype=torch.float64)
    b_provider = (PositiveParameters(trainable_init_values=b_raw) if trainable
                  else FixedParameters(b_raw))
    model = BeliefConditionedRFF(a_out, phi_out, psi_out, DenseMatrixParameters(b_provider))
    belief = LinearFF(a_in, phi_in,
                      FixedParameters(torch.tensor([[1.1, .5, .9]], dtype=torch.float64)),
                      psi_in, renormalize_h=True)
    return model, belief, b_provider


def test_conditional_normalization_with_different_reference_densities():
    model, belief, _ = _setup()
    x = torch.tensor([[-1.5], [-.1], [1.5]], dtype=torch.float64)
    y = torch.linspace(-12, 12, 4001, dtype=torch.float64)[:, None]
    for xx in x:
        p = model(y, conditioner=xx[None, :].expand_as(y), belief=belief)
        torch.testing.assert_close(torch.trapezoid(p, y[:, 0]), torch.tensor(1., dtype=p.dtype), atol=2e-5, rtol=2e-5)
    assert not torch.allclose(model.log_density(x, conditioner=x, belief=belief),
                              model.log_density(x, conditioner=x + 1, belief=belief))


def test_propagation_equals_direct_quadrature_and_preserves_mass():
    model, belief, _ = _setup()
    propagated = model.propagate(belief)
    assert propagated.phi is model.phi
    assert propagated.psi is model.psi
    assert propagated.a is model.a
    assert not propagated.is_auto_normalized()

    x = torch.linspace(-12, 12, 2501, dtype=torch.float64)[:, None]
    for yy in [-1.5, 0., 1.2]:
        y = torch.full_like(x, yy)
        joint = belief(x) * model(y, conditioner=x, belief=belief)
        expected = torch.trapezoid(joint, x[:, 0])
        actual = propagated(y[:1]).squeeze()
        torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(propagated.norm_constant().reciprocal().squeeze(), torch.tensor(1., dtype=x.dtype), atol=1e-9, rtol=1e-9)
    # After one step, the new incoming g is the output g of the previous step.
    twice = model.propagate(propagated)
    torch.testing.assert_close(twice.norm_constant().reciprocal().squeeze(), torch.tensor(1., dtype=x.dtype), atol=1e-9, rtol=1e-9)


def test_set_and_set_complement_are_unnormalized_and_differentiable():
    model, belief, _ = _setup(trainable=True)
    region = Hyperrectangle(torch.tensor([-.6], dtype=torch.float64), torch.tensor([.8], dtype=torch.float64))
    full = model.propagate(belief)
    restricted = model.propagate_set(belief, region)
    complement = model.propagate_set_complement(belief, region)
    x = torch.tensor([[-1.2], [0.], [1.4]], dtype=torch.float64)
    torch.testing.assert_close(restricted(x) + complement(x), full(x), atol=1e-10, rtol=1e-10)

    # Exact mass preservation under restriction and set complement.
    mass_R = belief.integrate(region)
    mass_prop = restricted.norm_constant().reciprocal()
    mass_outside = complement.norm_constant().reciprocal()
    torch.testing.assert_close(mass_R, mass_prop, atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(1. - mass_R, mass_outside, atol=1e-10, rtol=1e-10)
    # The next propagation must preserve the unnormalized surviving mass.
    next_survivors = model.propagate(complement)
    torch.testing.assert_close(next_survivors.norm_constant().reciprocal(), mass_outside,
                               atol=1e-10, rtol=1e-10)

    # Check the restricted result against direct input integration.
    xs = torch.linspace(-.6, .8, 1801, dtype=torch.float64)[:, None]
    ys = torch.full_like(xs, .2)
    expected = torch.trapezoid(belief(xs) * model(ys, conditioner=xs, belief=belief), xs[:, 0])
    torch.testing.assert_close(restricted(ys[:1]).squeeze(), expected, atol=2e-6, rtol=2e-5)

    loss = (model.log_density(x, conditioner=x, belief=belief).mean()
            + restricted(x).sum() + complement(x).sum())
    loss.backward()
    assert model.a._p.grad is not None
    assert belief.a._p.grad is not None
    assert model.phi.params()[0]._p.grad is not None
    assert belief.phi.params()[0]._p.grad is not None
    assert model.psi.params()[0]._p.grad is not None
    assert model.B._values._p.grad is not None
    for param in [model.a._p, belief.a._p, model.B._values._p]:
        assert torch.isfinite(param.grad).all()


def test_mismatched_input_basis_and_invalid_transition_rows():
    model, belief, _ = _setup()
    bad_belief = LinearFF(FixedParameters(torch.ones(1, 3, dtype=torch.float64)), _gaussians([0., 1., 2.]),
                          belief.c, belief.psi)
    with pytest.raises(ValueError, match='basis must have'):
        model.propagate(bad_belief)

    a = FixedParameters(torch.tensor([[.5, .5]], dtype=torch.float64))
    bad_B = DenseMatrixParameters(FixedParameters(torch.tensor(
        [[[1., 0., 0.], [0., 0., 0.]]], dtype=torch.float64)))
    bad = BeliefConditionedRFF(a, model.phi, model.psi, bad_B)
    with pytest.raises(ValueError, match='row of B'):
        bad.propagate(belief)


def test_two_dimensional_batched_rectangle_propagation():
    dtype = torch.float64

    def basis(centers):
        means = torch.tensor(centers, dtype=dtype).transpose(0, 1).unsqueeze(0)
        return SeparableGaussianBasis(
            FixedParameters(means),
            PositiveParameters(fixed_values=torch.ones_like(means) * .8),
        )

    input_phi = basis([[-1., 0.], [1.0, 1.1]])
    input_psi = basis([[0., -1.], [1., 0.], [-1., 1.]])
    out_phi = basis([[-.5, .5], [.7, 1.4]])
    out_psi = basis([[-1., .5], [1., -1.], [0., .9]])
    belief = LinearFF(
        FixedParameters(torch.tensor([[.5, .6]], dtype=dtype)), input_phi,
        FixedParameters(torch.tensor([[.7, .4, .5]], dtype=dtype)), input_psi,
        renormalize_h=True,
    )
    model = BeliefConditionedRFF(
        FixedParameters(torch.tensor([[.3, .8]], dtype=dtype)), out_phi, out_psi,
        DenseMatrixParameters(FixedParameters(torch.tensor(
            [[[.8, .1, .4], [.2, .5, .9]]], dtype=dtype))),
    )
    # These boxes do not overlap. The set method sums their propagated masses.
    boxes = Hyperrectangle(
        torch.tensor([[-2., -2.], [.1, -.5]], dtype=dtype),
        torch.tensor([[0., 2.], [2., 1.5]], dtype=dtype),
    )
    first = Hyperrectangle(boxes.low[0], boxes.high[0])
    second = Hyperrectangle(boxes.low[1], boxes.high[1])
    full = model.propagate(belief)
    region = model.propagate_set(belief, boxes)
    remainder = model.propagate_set_complement(belief, boxes)
    query = torch.tensor([[-1., 0.], [.4, .5], [2., -1.]], dtype=dtype)
    torch.testing.assert_close(region(query) + remainder(query), full(query), atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(
        region.norm_constant().reciprocal().squeeze(),
        (belief.integrate(first) + belief.integrate(second)).squeeze(),
        atol=1e-10, rtol=1e-10,
    )
