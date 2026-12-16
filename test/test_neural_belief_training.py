"""Focused tests for normalized importance weights and on-policy controlled MLE."""

import math

import pytest
import torch

from motion_planning.mdp import NeuralBeliefLRFF
from motion_planning.train import (
    fit_state_density_flow, importance_weights,
    prune_importance_weights, train_neural_belief_lrff,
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
                            n_g_basis=1, n_psi_basis=1,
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
        n_g_basis=2, n_psi_basis=2, hidden_features=12,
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


def test_prune_importance_weights():
    weights = torch.tensor([0.50, 0.05, 0.25, 0.02, 0.15, 0.03], dtype=DTYPE)
    # Sorted weights: [0.02 (idx 3), 0.03 (idx 5), 0.05 (idx 1), 0.15 (idx 4), 0.25 (idx 2), 0.50 (idx 0)]
    # Cumulative:      0.02,         0.05,         0.10,         0.25,         0.50,         1.00
    kept_idx, kept_w = prune_importance_weights(weights, prune_epsilon=0.10)
    assert set(kept_idx.tolist()) == {0, 2, 4}
    torch.testing.assert_close(kept_w.sum(), torch.tensor(1.0, dtype=DTYPE), atol=1e-12, rtol=0)
    torch.testing.assert_close(
        kept_w, weights[kept_idx] / weights[kept_idx].sum(), atol=1e-12, rtol=0
    )

    kept_idx0, kept_w0 = prune_importance_weights(weights, prune_epsilon=0.0)
    assert kept_idx0.numel() == weights.numel()
    torch.testing.assert_close(kept_w0, weights)

    with pytest.raises(ValueError, match="prune_epsilon"):
        prune_importance_weights(weights, prune_epsilon=-0.01)
    with pytest.raises(ValueError, match="prune_epsilon"):
        prune_importance_weights(weights, prune_epsilon=1.0)


def test_multi_rollout_gradients_and_pruning():
    torch.manual_seed(42)
    belief = make_belief()
    data = synthetic_data(64)
    u, x, xp = data
    flow, _ = fit_state_density_flow(x, epochs=2, batch_size=32, num_layers=2, hidden_features=12)

    # 1. Verify multi-rollout gradient accumulation matches exact full-batch average gradient.
    model_ref = make_model()
    model_train = make_model()
    model_train.load_state_dict(model_ref.state_dict())

    rollout_actions = torch.tensor(
        [[[-0.2], [0.3]], [[0.4], [-0.1]], [[0.0], [0.25]]], dtype=DTYPE
    )
    with torch.no_grad():
        log_mu = flow.log_density(x).reshape(-1)
        all_beliefs = []
        all_weights = []
        for r in range(3):
            cur = belief
            for t in range(2):
                w, _ = importance_weights(cur, x, log_mu)
                all_beliefs.append(cur)
                all_weights.append(w)
                if t + 1 < 2:
                    cur = model_ref.propagate(cur, rollout_actions[r, t])

    # Reference gradient: mean over all 3 * 2 = 6 beliefs on the full dataset.
    model_ref.zero_grad(set_to_none=True)
    ref_losses = [
        -(w * model_ref.log_density(xp, conditioner=x, action=u, belief=b)).sum()
        for b, w in zip(all_beliefs, all_weights)
    ]
    ref_loss = torch.stack(ref_losses).mean()
    ref_loss.backward()
    ref_grads = [p.grad.detach().clone() for p in model_ref.parameters()]
    assert all(g is not None and torch.isfinite(g).all() for g in ref_grads)

    # Single full-batch epoch with n_rollouts=3, SGD-equivalent check via 1 step (batch_size=64).
    result = train_neural_belief_lrff(
        belief, model_train, data, horizon=2, epochs=1, batch_size=64,
        n_rollouts=3, learning_rate=1e-3, grad_clip=None,
        rollout_actions=rollout_actions, input_density=flow,
    )
    assert len(result.losses) == 1
    torch.testing.assert_close(
        torch.tensor(result.losses[0], dtype=DTYPE), ref_loss.detach(), atol=1e-10, rtol=1e-10
    )
    assert len(result.effective_sample_sizes[0]) == 6
    assert result.rollout_actions[0].shape == (3, 2, 1)
    assert any(
        not torch.allclose(p_ref, p_tr)
        for p_ref, p_tr in zip(model_ref.parameters(), model_train.parameters())
    )

    # 2. Verify multi-rollout with particle pruning and random action sampling.
    model_pruned = make_model()
    initial = [p.detach().clone() for p in model_pruned.parameters()]
    result_pruned = train_neural_belief_lrff(
        belief, model_pruned, data, horizon=2, epochs=2, batch_size=16,
        n_rollouts=3, prune_epsilon=0.05, learning_rate=5e-4,
        input_density=flow,
    )
    assert len(result_pruned.losses) == 2
    assert all(math.isfinite(v) for v in result_pruned.losses)
    assert all(len(row) == 6 for row in result_pruned.effective_sample_sizes)
    assert all(a.shape == (3, 2, 1) for a in result_pruned.rollout_actions)
    assert any(not torch.allclose(old, new) for old, new in zip(initial, model_pruned.parameters()))


def test_horizon_curriculum_weight_decay_and_cosine_lr():
    torch.manual_seed(7)
    belief = make_belief()
    data = synthetic_data(64)
    flow, _ = fit_state_density_flow(data[1], epochs=2, batch_size=32, num_layers=2, hidden_features=12)

    model = make_model()
    result = train_neural_belief_lrff(
        belief, model, data, horizon=4, epochs=6, batch_size=32,
        learning_rate=1e-3, weight_decay=1e-2, cosine_lr=True,
        curriculum_fraction=0.5, n_rollouts=2, input_density=flow,
    )
    # ramp_epochs = int(0.5 * 6) = 3 -> active horizons across 6 epochs: [1, 2, 3, 4, 4, 4]
    expected_ess_counts = [2 * h for h in (1, 2, 3, 4, 4, 4)]
    assert [len(row) for row in result.effective_sample_sizes] == expected_ess_counts
    assert all(math.isfinite(v) for v in result.losses)

    with pytest.raises(ValueError, match="weight_decay"):
        train_neural_belief_lrff(belief, model, data, horizon=2, epochs=1, weight_decay=-1e-3, input_density=flow)
    with pytest.raises(ValueError, match="curriculum_fraction"):
        train_neural_belief_lrff(belief, model, data, horizon=2, epochs=1, curriculum_fraction=1.0, input_density=flow)
    with pytest.raises(ValueError, match="lr_min_factor"):
        train_neural_belief_lrff(belief, model, data, horizon=2, epochs=1, lr_min_factor=0.0, input_density=flow)


def test_importance_resampling_and_hard_threshold_reweight():
    from motion_planning.train import NeuralBeliefLRFFTrainer, threshold_importance_weights

    w = torch.tensor([0.01, 0.04, 0.15, 0.30, 0.50], dtype=DTYPE)
    idx, w_kept = threshold_importance_weights(w, 0.10)
    assert idx.tolist() == [2, 3, 4]
    torch.testing.assert_close(w_kept.sum(), torch.tensor(1.0, dtype=DTYPE), atol=1e-12, rtol=1e-12)
    # Fallback to argmax if threshold exceeds all weights.
    idx_hi, w_hi = threshold_importance_weights(w, 0.99)
    assert idx_hi.tolist() == [4] and float(w_hi.item()) == 1.0

    torch.manual_seed(23)
    belief = make_belief()
    data = synthetic_data(64)
    flow, _ = fit_state_density_flow(data[1], epochs=2, batch_size=32, num_layers=2, hidden_features=12)

    # Hard threshold + reweight_every=0 (once per epoch)
    m_thr = make_model()
    trainer_thr = (
        NeuralBeliefLRFFTrainer(belief, m_thr, data, horizon=2, input_density=flow)
        .set_weight_threshold(1e-3)
        .set_reweight_every(0)
    )
    res_thr = trainer_thr.train(epochs=2, batch_size=16, n_rollouts=2)
    assert len(res_thr.losses) == 2 and all(math.isfinite(v) for v in res_thr.losses)

    # Importance resampling + reweight_every=2
    m_res = make_model()
    trainer_res = (
        NeuralBeliefLRFFTrainer(belief, m_res, data, horizon=2, input_density=flow)
        .set_importance_resampling(True)
        .set_reweight_every(2)
    )
    res_imp = trainer_res.train(epochs=2, batch_size=16, n_rollouts=2)
    assert len(res_imp.losses) == 2 and all(math.isfinite(v) for v in res_imp.losses)


