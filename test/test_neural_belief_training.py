"""Focused tests for normalized importance weights and on-policy controlled MLE."""

import math

import pytest
import torch

from motion_planning.mdp import NeuralBeliefLRFF
from motion_planning.train import (
    fit_state_density_flow, importance_weights,
    train_neural_belief_lrff,
)
from rational_factor.models.basis_functions import SeparableGaussianBasis
from rational_factor.models.belief_encoders import EvaluationEncoder
from rational_factor.models.factor_forms import LinearFF
from rational_factor.models.parameters import FixedParameters

DTYPE = torch.float64


def make_belief():
    # Product of two Gaussian basis functions, normalized automatically.
    def basis(loc, std):
        return SeparableGaussianBasis(
            FixedParameters(torch.tensor([[[loc]]], dtype=DTYPE)),
            FixedParameters(torch.tensor([[[std]]], dtype=DTYPE)),
        )
    return LinearFF(
        FixedParameters(torch.ones((1, 1), dtype=DTYPE)), basis(0.0, 1.0),
        FixedParameters(torch.ones((1, 1), dtype=DTYPE)), basis(0.6, 1.0),
        renormalize_h=True,
    )


def make_model():
    torch.manual_seed(123)
    encoder = EvaluationEncoder(dim=1, n_points=3, encoding_dim=4,
                                hidden_features=12, num_hidden_layers=1)
    return NeuralBeliefLRFF(features=1, action_features=1, encoder=encoder,
                            n_g_basis=1, n_psi_basis=3,
                            hidden_features=12, num_hidden_layers=1).double()


def synthetic_data(n=128):
    x = torch.randn(n, 1, dtype=DTYPE)
    u = 0.75 * torch.randn(n, 1, dtype=DTYPE)
    xp = 0.5 * x + 0.7 * u + 0.08 * torch.randn_like(x)
    return u, x, xp


def test_flow_density_is_normalized_and_trainable():
    torch.manual_seed(7)
    x = torch.randn(128, 1, dtype=DTYPE)
    flow, history = fit_state_density_flow(x, epochs=3, batch_size=32,
                                           num_layers=2, hidden_features=12)
    assert len(history) == 3
    assert all(math.isfinite(h) for h in history)
    assert all(not p.requires_grad for p in flow.parameters())
    grid = torch.linspace(-18., 18., 5001, dtype=DTYPE).unsqueeze(-1)
    mass = torch.trapezoid(flow(grid), grid[:, 0])
    torch.testing.assert_close(mass, torch.tensor(1.0, dtype=DTYPE), atol=1e-4, rtol=1e-4)


def test_importance_weights_correct_sampling_density():
    torch.manual_seed(5)
    x = torch.randn(10000, 1, dtype=DTYPE)
    log_mu = torch.distributions.Normal(0., 1.).log_prob(x[:, 0])
    weights, ess = importance_weights(make_belief(), x, log_mu, eval_batch_size=300)
    assert weights.shape == (x.shape[0],)
    torch.testing.assert_close(weights.sum(), weights.new_tensor(1.), atol=1e-12, rtol=0)
    assert 100 < ess < 10000
    # N(0,1) times N(0.6,1) is N(0.3, 0.5).
    torch.testing.assert_close((weights * x[:, 0]).sum(), x.new_tensor(0.3), atol=.06, rtol=0)


def test_train_one_and_multiple_rollout_steps_with_different_controls():
    model, belief = make_model(), make_belief()
    data = synthetic_data(72)
    initial = [p.detach().clone() for p in model.parameters()]
    result = train_neural_belief_lrff(
        belief, model, data, horizon=2, epochs=2, batch_size=18,
        flow_epochs=2, flow_batch_size=24, flow_layers=2,
        flow_hidden_features=12, learning_rate=4e-4,
        rollout_actions=torch.tensor([[-.2], [.4]], dtype=DTYPE),
    )
    assert len(result.losses) == 2 and len(result.flow_losses) == 2
    assert len(result.effective_sample_sizes) == 2
    assert all(len(row) == 2 for row in result.effective_sample_sizes)
    assert all(math.isfinite(v) for v in result.losses)
    assert all(all(ess >= 1 for ess in row) for row in result.effective_sample_sizes)
    assert any(not torch.allclose(old, new) for old, new in zip(initial, model.parameters()))
    assert all(not p.requires_grad for p in result.input_density.parameters())
    assert result.rollout_actions[0].shape == (2, 1)
    with torch.no_grad():
        propagated = model.propagate(belief, torch.tensor([.5], dtype=DTYPE))
        torch.testing.assert_close(propagated.norm_constant().reciprocal().squeeze(),
                                   torch.tensor(1., dtype=DTYPE), atol=1e-9, rtol=1e-9)


def test_validation_and_ess_rejection():
    model, belief = make_model(), make_belief()
    data = synthetic_data(20)
    with pytest.raises(ValueError, match='all rollout beliefs'):
        train_neural_belief_lrff(belief, model, data, 1,
                                epochs=1, flow_epochs=1, batch_size=8,
                                min_effective_samples=100.)
    with pytest.raises(ValueError, match='u must have'):
        train_neural_belief_lrff(belief, model, (data[0][:5], data[1], data[2]), 2,
                                epochs=1, flow_epochs=1)


def test_two_dimensional_flow_and_action_batch_gradient():
    torch.manual_seed(17)
    x = torch.randn(80, 2, dtype=DTYPE)
    flow, _ = fit_state_density_flow(x, epochs=1, batch_size=32, num_layers=2, hidden_features=10)
    assert flow.log_density(x).shape == (80,)
    assert torch.isfinite(flow.log_density(x)).all()

    def basis(means, std=.9):
        mean = torch.tensor(means, dtype=DTYPE).T.unsqueeze(0)
        return SeparableGaussianBasis(FixedParameters(mean),
                                      FixedParameters(torch.full_like(mean, std)))
    belief = LinearFF(
        FixedParameters(torch.tensor([[.4, .6]], dtype=DTYPE)),
        basis([[-.7, 0.], [.8, .2]]),
        FixedParameters(torch.tensor([[.6, .4]], dtype=DTYPE)),
        basis([[.1, .1], [1.0, -.1]]),
        renormalize_h=True,
    )
    encoder = EvaluationEncoder(dim=2, n_points=4, encoding_dim=5,
                                hidden_features=10, num_hidden_layers=1)
    mdp = NeuralBeliefLRFF(
        features=2, action_features=2, encoder=encoder,
        n_g_basis=2, n_psi_basis=3, hidden_features=12,
        num_hidden_layers=1,
    ).double()
    u = torch.randn(11, 2, dtype=DTYPE)
    xs = torch.randn(11, 2, dtype=DTYPE)
    yp = xs + 0.2 * u
    out = mdp.log_density(yp, conditioner=xs, action=u, belief=belief)
    assert out.shape == (11,) and torch.isfinite(out).all()
    (-out.mean()).backward()
    assert all(any(p.grad is not None and torch.isfinite(p.grad).all()
                   for p in module.parameters())
               for module in (mdp.encoder, mdp.a, mdp.B._values))
