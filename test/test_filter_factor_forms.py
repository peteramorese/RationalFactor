import pytest
import torch

from rational_factor.models.basis_functions import (
    BernsteinBasis,
    GaussianBasis,
    SeparableGaussianBasis,
    ShiftedLegendreBasis,
)
from rational_factor.models.filter_factor_forms import Linear2FF, LinearR2FF, LinearRF
from rational_factor.models.parameters import FixedParameters, PositiveParameters, TrainableParameters
from rational_factor.tools.propagate import propagate_and_update
from rational_factor.tools.set import Hyperrectangle


def basis(centers):
    centers = torch.tensor(centers, dtype=torch.float64)[None, None, :]
    widths = torch.full_like(centers, 0.8)
    return SeparableGaussianBasis(FixedParameters(centers), PositiveParameters(fixed_values=widths))


def weights(values):
    return PositiveParameters(fixed_values=torch.tensor(values, dtype=torch.float64))


def test_filter_normalization_and_recursion():
    xi, phi, psi, psi0, zeta = (
        basis([-1.0, 1.0]), basis([-0.5, 0.5]), basis([-1.0, 1.0]),
        basis([0.0, 1.5]), basis([-0.7, 0.7]),
    )
    d, a, c = weights([[0.7, 1.1]]), weights([[0.9, 0.6]]), weights([[1.0, 0.3]])
    E = weights([[[0.8, 0.2], [0.3, 0.7]]])
    B = weights([[[0.7, 0.3], [0.4, 0.6]]])
    observation = LinearRF(d, xi, zeta, E)
    transition = LinearR2FF(d, xi, a, phi, psi, B)
    initial = Linear2FF(d, xi, a, phi, c, psi0)

    # Integrating each conditional density returns its denominator.
    omega = xi.Omega3(phi, psi)[0]
    t = torch.einsum('kij,k,i->j', omega, d()[0], a()[0])
    assert torch.allclose(transition.effective_matrix() @ t, a()[0], atol=1e-12)
    assert torch.allclose(observation.effective_matrix().T @ zeta.Omega1()[0], d()[0], atol=1e-12)

    x = torch.tensor([[-0.8], [0.2], [1.1]], dtype=torch.float64)
    assert torch.isfinite(transition.log_density(x, conditioner=x)).all()
    assert torch.isfinite(observation.log_density(x, conditioner=x)).all()

    priors, posteriors = propagate_and_update(
        initial, transition, observation,
        [torch.tensor([0.25], dtype=torch.float64), None, torch.tensor([-0.4], dtype=torch.float64)],
    )
    assert len(priors) == 3 and len(posteriors) == 4
    for belief in posteriors + priors:
        mass = belief.mass() * (belief.norm_constant() if belief.renormalize_h else 1)
        assert torch.allclose(mass, torch.ones_like(mass), atol=1e-10)
        assert torch.isfinite(belief.log_density(x)).all()


def test_omega_return_log_positive_and_signed():
    b1 = SeparableGaussianBasis(
        FixedParameters(torch.tensor([[[-1.0, 1.0]]], dtype=torch.float64)),
        PositiveParameters(fixed_values=torch.tensor([[[0.7, 0.9]]], dtype=torch.float64)),
        coeffs=PositiveParameters(fixed_values=torch.tensor([[0.6, 1.4]], dtype=torch.float64)),
    )
    b2 = SeparableGaussianBasis(
        FixedParameters(torch.tensor([[[-0.4, 0.8]]], dtype=torch.float64)),
        PositiveParameters(fixed_values=torch.tensor([[[0.8, 0.5]]], dtype=torch.float64)),
        coeffs=PositiveParameters(fixed_values=torch.tensor([[1.2, 0.5]], dtype=torch.float64)),
    )
    b3 = SeparableGaussianBasis(
        FixedParameters(torch.tensor([[[0.0, 1.5]]], dtype=torch.float64)),
        PositiveParameters(fixed_values=torch.tensor([[[0.6, 1.1]]], dtype=torch.float64)),
    )
    assert torch.allclose(b1.Omega1(return_log=True).exp(), b1.Omega1(), atol=1e-12)
    assert torch.allclose(b1.Omega2(b2, return_log=True).exp(), b1.Omega2(b2).to_dense(), atol=1e-12)
    assert torch.allclose(b1.Omega3(b2, b3, return_log=True).exp(), b1.Omega3(b2, b3), atol=1e-12)
    assert torch.allclose(b1.Omega22(b2, return_log=True).exp(), b1.Omega22(b2).to_dense(), atol=1e-12)

    # Full-covariance GaussianBasis return_log matches linear values.
    g1 = GaussianBasis(
        FixedParameters(torch.tensor([[[-0.5], [0.9]]], dtype=torch.float64)),
        FixedParameters(torch.tensor([[[[0.6]], [[0.8]]]], dtype=torch.float64)),
        coeffs=PositiveParameters(fixed_values=torch.tensor([[0.7, 1.3]], dtype=torch.float64)),
    )
    g2 = GaussianBasis(
        FixedParameters(torch.tensor([[[0.2], [-1.1]]], dtype=torch.float64)),
        FixedParameters(torch.tensor([[[[0.5]], [[0.9]]]], dtype=torch.float64)),
    )
    assert torch.allclose(g1.Omega1(return_log=True).exp(), g1.Omega1(), atol=1e-12)
    assert torch.allclose(g1.Omega2(g2, return_log=True).exp(), g1.Omega2(g2).to_dense(), atol=1e-12)
    assert torch.allclose(g1.Omega3(g2, b1, return_log=True).exp(), g1.Omega3(g2, b1), atol=1e-12)
    assert torch.allclose(g1.Omega22(g2, return_log=True).exp(), g1.Omega22(g2).to_dense(), atol=1e-12)

    # Positive polynomial basis supports return_log=True.
    bern = BernsteinBasis(dim=1, n_basis=3, dtype=torch.float64)
    assert torch.allclose(bern.Omega3(bern, bern, return_log=True).exp(), bern.Omega3(bern, bern), atol=1e-12)

    # Signed basis preserves negative entries with return_log=False and rejects return_log=True.
    leg = ShiftedLegendreBasis(dim=1, n_basis=3, dtype=torch.float64)
    half = Hyperrectangle(torch.tensor([0.0], dtype=torch.float64), torch.tensor([0.5], dtype=torch.float64))
    assert (leg.Omega2(leg, domain=half).to_dense() < 0).any()
    with pytest.raises(ValueError):
        leg.Omega2(leg, domain=half, return_log=True)

    # Negative coeffs work with return_log=False and reject return_log=True.
    signed = SeparableGaussianBasis(
        FixedParameters(torch.tensor([[[-1.0, 1.0]]], dtype=torch.float64)),
        PositiveParameters(fixed_values=torch.tensor([[[0.7, 0.9]]], dtype=torch.float64)),
        coeffs=FixedParameters(torch.tensor([[-1.0, 1.0]], dtype=torch.float64)),
    )
    assert (signed.Omega1()[:, 0] < 0).all()
    with pytest.raises(ValueError):
        signed.Omega1(return_log=True)


def test_r2ff_log_space_stability_under_tiny_moments():
    # Far-away psi component drives linear moment far below float32 tiny (~1e-38).
    xi = SeparableGaussianBasis(
        FixedParameters(torch.tensor([[[0.0, 0.5]]], dtype=torch.float32)),
        PositiveParameters(fixed_values=torch.tensor([[[0.3, 0.3]]], dtype=torch.float32)),
    )
    phi = SeparableGaussianBasis(
        TrainableParameters.from_values(torch.tensor([[[0.0, 0.5]]], dtype=torch.float32)),
        PositiveParameters.from_values(torch.tensor([[[0.5, 0.5]]], dtype=torch.float32), epsilon=0.01),
    )
    psi = SeparableGaussianBasis(
        TrainableParameters.from_values(torch.tensor([[[0.0, 20.0]]], dtype=torch.float32)),
        PositiveParameters.from_values(torch.tensor([[[0.5, 0.5]]], dtype=torch.float32), epsilon=0.01),
    )
    d = PositiveParameters(fixed_values=torch.tensor([[1.0, 1.0]], dtype=torch.float32))
    a = PositiveParameters.from_values(torch.tensor([[1.0, 1.0]], dtype=torch.float32))
    B = PositiveParameters.from_values(torch.ones((1, 2, 2), dtype=torch.float32))
    transition = LinearR2FF(d, xi, a, phi, psi, B)

    assert transition.log_moment().min().item() < -100.0
    x = torch.tensor([[0.0], [0.5], [1.0]], dtype=torch.float32)
    xp = torch.tensor([[0.1], [0.4], [19.8]], dtype=torch.float32)
    loss = -transition.log_density(xp, conditioner=x).mean()
    assert torch.isfinite(loss)
    loss.backward()
    for p in transition.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()

    # Propagate and evaluate density cleanly even when linear moment underflows float32.
    with torch.no_grad():
        c = PositiveParameters(fixed_values=torch.tensor([[1.0, 1.0]], dtype=torch.float32))
        initial = Linear2FF.from_r2ff(transition, psi, c)
        prior = transition.propagate(initial)
        assert torch.allclose(prior.mass(), torch.ones(()), atol=1e-4)
        assert torch.isfinite(prior(x)).all()
        assert torch.isfinite(prior(xp)).all()
