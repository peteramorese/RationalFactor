"""NeuralBeliefLRFF: controlled conditional density and exact belief propagation."""

import pytest
import torch

from motion_planning.mdp import NeuralBeliefLRFF
from rational_factor.models.basis_functions import SeparableGaussianBasis
from rational_factor.models.belief_encoders import (
    EvaluationEncoder, InnerProductEncoder, FactorFormInnerProductEncoder,
    MomentEncoder, linear_ff_moments,
)
from rational_factor.models.factor_forms import LinearFF
from rational_factor.models.parameters import FixedParameters, TrainableParameters
from rational_factor.tools.set import Hyperrectangle


DTYPE = torch.float64


def basis(means, std=0.8, trainable=False):
    centers = torch.tensor(means, dtype=DTYPE)  # (basis, dim)
    mean = centers.T.unsqueeze(0)  # (1, dim, basis)
    wrap = lambda x: (TrainableParameters(trainable_init_values=x)
                      if trainable else FixedParameters(x))
    return SeparableGaussianBasis(wrap(mean), FixedParameters(torch.full_like(mean, std)))


def setup(dim=1, encoder_type=EvaluationEncoder, *, trainable_input=False,
          center_psi_on_belief_mean=True):
    torch.manual_seed(41)
    if dim == 1:
        g_centers = [[-1.], [1.1]]
        h_centers = [[-.5], [0.8], [1.7]]
    else:
        g_centers = [[-1., -.5], [1.1, 0.6]]
        h_centers = [[-.5, -.3], [.8, .4], [1.7, 1.2]]
    if encoder_type is EvaluationEncoder:
        encoder = encoder_type(dim, n_points=4, encoding_dim=6,
                               hidden_features=12, num_hidden_layers=1)
    elif encoder_type is MomentEncoder:
        encoder = encoder_type(dim, encoding_dim=6,
                               hidden_features=12, num_hidden_layers=1)
    else:
        encoder = encoder_type(dim, n_basis=4, encoding_dim=6,
                               hidden_features=12, num_hidden_layers=1)
    model = NeuralBeliefLRFF(
        features=dim, action_features=2, encoder=encoder,
        n_g_basis=2, n_psi_basis=2, hidden_features=16,
        num_hidden_layers=1,
        center_psi_on_belief_mean=center_psi_on_belief_mean,
    ).double()
    assert model.phi is model.psi
    belief = LinearFF(
        FixedParameters(torch.tensor([[.35, .65]], dtype=DTYPE)),
        basis(g_centers, trainable=trainable_input),
        FixedParameters(torch.tensor([[.8, .45, .5]], dtype=DTYPE)),
        basis(h_centers, trainable=trainable_input),
        renormalize_h=True,
    )
    return model, belief


def action(a, b=0.2):
    return torch.tensor([a, b], dtype=DTYPE)


@pytest.mark.parametrize('encoder_type', [
    EvaluationEncoder, InnerProductEncoder, FactorFormInnerProductEncoder, MomentEncoder,
])
def test_encoders_and_two_step_propagation(encoder_type):
    model, belief = setup(encoder_type=encoder_type)
    first = model.propagate(belief, action(.4))
    second = model.propagate(first, action(-.6))
    for candidate in (first, second):
        torch.testing.assert_close(
            candidate.norm_constant().reciprocal().squeeze(),
            torch.tensor(1., dtype=DTYPE), atol=5e-12, rtol=5e-12,
        )
        assert not candidate.is_auto_normalized()
        assert isinstance(candidate.a, FixedParameters)
        assert candidate.phi is candidate.psi
        assert all(isinstance(p, FixedParameters) for p in candidate.phi.params())
        assert all(isinstance(p, FixedParameters) for p in candidate.psi.params())
        assert all(p().shape[0] == 1 for p in candidate.phi.params())
    assert all(p.requires_grad for p in model.parameters())


def test_conditional_log_density_normalizes_with_distinct_controls_and_state_bases():
    model, belief = setup()
    x = torch.tensor([[-1.2], [0.], [1.]], dtype=DTYPE)
    u = torch.tensor([[0.2, .4], [-.5, .1], [1.1, -.7]], dtype=DTYPE)
    # A different action for each observation, but one shared input belief.
    out = model.log_density(x+.2, conditioner=x, action=u, belief=belief)
    assert out.shape == (3,)
    torch.testing.assert_close(model(x+.2, conditioner=x, action=u, belief=belief), out.exp())
    y = torch.linspace(-10, 10, 2201, dtype=DTYPE)[:, None]
    for xx, uu in zip(x, u):
        cond = xx.unsqueeze(0).expand_as(y)
        density = model(y, conditioner=cond, action=uu, belief=belief)
        torch.testing.assert_close(
            torch.trapezoid(density, y[:, 0]),
            torch.tensor(1., dtype=DTYPE), atol=1e-5, rtol=1e-5,
        )
    a = model.log_density(x+.2, conditioner=x, action=action(.3), belief=belief)
    b = model.log_density(x+.2, conditioner=x, action=action(-1), belief=belief)
    assert torch.max(torch.abs(a-b)) > 1e-6
    # The fixed batch action and its broadcast batch equivalent agree.
    torch.testing.assert_close(
        a,
        model.log_density(x+.2, conditioner=x, action=action(.3)[None].expand(3,-1), belief=belief),
        atol=1e-12, rtol=1e-12,
    )


def test_propagate_matches_direct_quadrature_and_changes_with_control():
    model, belief = setup()
    u = action(.7)
    output = model.propagate(belief, u)
    xs = torch.linspace(-9, 9, 1801, dtype=DTYPE)[:, None]
    for yy in [-.6, .3, 1.4]:
        yp = torch.full_like(xs, yy)
        true_integral = torch.trapezoid(
            belief(xs) * model(yp, conditioner=xs, action=u, belief=belief),
            xs[:, 0],
        )
        torch.testing.assert_close(output(yp[:1]).squeeze(), true_integral,
                                   atol=2e-6, rtol=2e-5)
    output_alt = model.propagate(belief, action(-.7))
    assert not torch.allclose(output(xs[::200]), output_alt(xs[::200]))
    # The first result must remain unchanged when predicting with a new control.
    frozen = output(xs[::200])
    model.propagate(output, action(-1.2))
    torch.testing.assert_close(output(xs[::200]), frozen)


def test_restricted_complement_and_difference_with_batched_boxes():
    model, belief = setup(dim=2)
    u = action(.3, -.2)
    boxes = Hyperrectangle(
        torch.tensor([[-1.8, -2.0], [.4, -.2]], dtype=DTYPE),
        torch.tensor([[0., 2.0], [2.0, 1.2]], dtype=DTYPE),
    )
    include = Hyperrectangle(torch.tensor([-2., -1.5], dtype=DTYPE),
                             torch.tensor([1.6, 1.5], dtype=DTYPE))
    exclude = Hyperrectangle(torch.tensor([-.2, -.8], dtype=DTYPE),
                             torch.tensor([.9, .9], dtype=DTYPE))
    full = model.propagate(belief, u)
    restricted = model.propagate_set(belief, u, boxes)
    surviving = model.propagate_set_complement(belief, u, boxes)
    diff = model.propagate_set_difference(belief, u, include, exclude)
    xs = torch.tensor([[0.2, -.5], [-.7, 1.], [1.1, .3]], dtype=DTYPE)
    torch.testing.assert_close(restricted(xs)+surviving(xs), full(xs), atol=1e-11, rtol=1e-11)
    mass_R = sum(belief.integrate(Hyperrectangle(low, high))
                 for low, high in zip(boxes.low, boxes.high))
    torch.testing.assert_close(restricted.norm_constant().reciprocal(), mass_R,
                               atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(surviving.norm_constant().reciprocal(), 1-mass_R,
                               atol=1e-10, rtol=1e-10)
    expected_diff = (belief.integrate(include) - belief.integrate(include.intersection(exclude)))
    torch.testing.assert_close(diff.norm_constant().reciprocal(), expected_diff,
                               atol=1e-10, rtol=1e-10)
    # An unnormalized surviving belief retains its mass under a second step.
    twice = model.propagate(surviving, action(-.4))
    torch.testing.assert_close(twice.norm_constant().reciprocal(),
                               surviving.norm_constant().reciprocal(), atol=1e-10, rtol=1e-10)


def test_gradients_reach_encoder_all_output_heads_input_belief_and_action():
    model, belief = setup(trainable_input=True)
    u = action(.5).requires_grad_()
    xs = torch.tensor([[-.4], [.5], [1.7]], dtype=DTYPE)
    first = model.propagate(belief, u)
    second = model.propagate_set_complement(
        first, action(-.2),
        Hyperrectangle(torch.tensor([-.2], dtype=DTYPE), torch.tensor([.8], dtype=DTYPE)),
    )
    loss = (second(xs) * torch.tensor([1., 2., 3.], dtype=DTYPE)).sum() + \
        model.log_density(xs + .2, conditioner=xs, action=u, belief=belief).sum()
    loss.backward()
    assert u.grad is not None and torch.isfinite(u.grad).all() and u.grad.abs().sum() > 0
    for name, net in [('encoder', model.encoder), ('a', model.a),
                      ('g_means', model.phi.params()[0]), ('g_std', model.phi.params()[1]),
                      ('psi_means', model.psi.params()[0]), ('psi_std', model.psi.params()[1]),
                      ('B', model.B._values)]:
        grads = [p.grad for p in net.parameters()]
        assert any(g is not None and torch.isfinite(g).all() and g.abs().sum() > 0
                   for g in grads), f"no gradient for {name}"
    assert belief.phi.params()[0]._p.grad is not None
    assert belief.psi.params()[0]._p.grad is not None


def test_action_validation_and_input_basis_count():
    model, belief = setup()
    with pytest.raises(ValueError, match='one action'):
        model.propagate(belief, torch.ones(5, 2, dtype=DTYPE))
    with pytest.raises(ValueError, match='action batch'):
        xs = torch.ones(4, 1, dtype=DTYPE)
        model.log_density(xs, conditioner=xs, belief=belief, action=torch.ones(3,2, dtype=DTYPE))
    incompatible = LinearFF(
        FixedParameters(torch.ones(1, 3, dtype=DTYPE)),
        basis([[-1.], [0.], [1.]]), belief.c, belief.psi,
    )
    with pytest.raises(ValueError, match='basis must have'):
        model.propagate(incompatible, action(.1))


def test_motion_planning_objective_and_control_gradients():
    from motion_planning.controller import TrainableController
    from motion_planning.objectives import reach_avoid_safe_probabilities

    model, belief = setup(dim=2)
    controller = TrainableController(
        trainable_init_values=torch.tensor([[.2, -.1], [-.4, .3]], dtype=DTYPE)
    )
    obstacles = Hyperrectangle(
        torch.tensor([-.1, -.1], dtype=DTYPE), torch.tensor([.2, .2], dtype=DTYPE)
    )
    goal = Hyperrectangle(
        torch.tensor([.8, .7], dtype=DTYPE), torch.tensor([1.8, 1.7], dtype=DTYPE)
    )
    safe = Hyperrectangle(
        torch.tensor([-4., -4.], dtype=DTYPE), torch.tensor([4., 4.], dtype=DTYPE)
    )
    masses = reach_avoid_safe_probabilities(belief, model, controller, obstacles, goal, safe)
    assert masses.shape == (3,)
    assert torch.isfinite(masses).all()
    masses.sum().backward()
    assert torch.isfinite(controller._p.grad).all()
    assert controller._p.grad.abs().sum() > 0


def test_state_dict_preserves_neural_parameter_heads_and_encoder():
    model, belief = setup()
    inputs = torch.tensor([[-.3], [.5]], dtype=DTYPE)
    before = model.log_density(inputs + .2, conditioner=inputs,
                               action=action(.4), belief=belief)
    new_model, _ = setup()
    with torch.no_grad():
        for p in new_model.parameters():
            p.add_(.25)
    new_model.load_state_dict(model.state_dict())
    after = new_model.log_density(inputs + .2, conditioner=inputs,
                                  action=action(.4), belief=belief)
    torch.testing.assert_close(before, after, atol=1e-12, rtol=1e-12)


def test_center_psi_on_belief_mean_shifts_output_means():
    centered, belief = setup(dim=2, encoder_type=MomentEncoder, center_psi_on_belief_mean=True)
    uncentered, _ = setup(dim=2, encoder_type=MomentEncoder, center_psi_on_belief_mean=False)
    uncentered.load_state_dict(centered.state_dict())
    u = action(.3, -.2)
    b_cent = centered.propagate(belief, u)
    b_unc = uncentered.propagate(belief, u)
    mu_cent, s_cent = b_cent.psi.means_stds()
    mu_unc, s_unc = b_unc.psi.means_stds()
    b_mean, _ = linear_ff_moments(belief)
    torch.testing.assert_close(mu_cent, mu_unc + b_mean.unsqueeze(-1), atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(s_cent, s_unc, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(
        b_cent.norm_constant().reciprocal().squeeze(),
        torch.tensor(1., dtype=DTYPE), atol=5e-12, rtol=5e-12,
    )


def test_neural_multi_parameters_shared_network_and_single_forward():
    from rational_factor.models.parameters import NeuralMultiParameters, NeuralParameters

    model, belief = setup(dim=2, encoder_type=MomentEncoder)
    assert isinstance(model.parameter_net, NeuralMultiParameters)
    assert isinstance(model.parameter_net, NeuralParameters)
    # All four parameter heads share the single NeuralMultiParameters module.
    for provider in (model.a, model.psi.params()[0], model.psi.params()[1], model.B._values):
        assert provider.parameter_modules() == [model.parameter_net]

    calls = 0
    orig_call = NeuralParameters.__call__

    def counted_call(self, **context):
        nonlocal calls
        if self is model.parameter_net:
            calls += 1
        return orig_call(self, **context)

    NeuralParameters.__call__ = counted_call
    try:
        u = action(.3, -.2)
        _ = model.propagate(belief, u)
        assert calls == 1
        xs = torch.randn(4, 2, dtype=DTYPE)
        _ = model.log_density(xs + 0.1, conditioner=xs, action=u.expand(4, -1), belief=belief)
        assert calls == 2
    finally:
        NeuralParameters.__call__ = orig_call

