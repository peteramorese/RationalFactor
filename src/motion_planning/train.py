"""On-policy, importance-weighted conditional MLE for NeuralBeliefLRFF.

Given offline transitions (u, x, xp), first fit a normalizing flow to their
input-state marginal mu(x).  For each epoch, roll out K beliefs using the
current model and actions drawn from the available controls.  Then each SGD
minibatch receives the *same* K beliefs and their globally normalized
importance weights p_t(x_i)/mu(x_i), with individual u_i in the conditional
likelihood.  One epoch processes the complete transition dataset K times.

Rollout beliefs are collected under no_grad (DAgger-style data aggregation),
so SGD targets do not move or backpropagate through earlier rollout steps.
The transition model is updated; the separately fitted flow is frozen.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from motion_planning.mdp import NeuralBeliefLRFF
from normalizing_flow.composite_model import CompositeDensityModel
from rational_factor.models.density_model import DensityModel
from rational_factor.models.distributions import Gaussian
from rational_factor.models.factor_forms import LinearFF
import rational_factor.models.loss as loss_fn
from rational_factor.models.train import Trainer


def fit_state_density_flow(
    x: torch.Tensor, *, epochs: int = 20, batch_size: int = 256,
    learning_rate: float = 1e-3, num_layers: int = 3,
    hidden_features: int = 32, transform: str = "maf",
    grad_clip: float | None = 10.0, verbose: bool = True,
) -> tuple[CompositeDensityModel, list[float]]:
    """Fit mu(x) by maximum likelihood using Trainer and return (frozen flow, epoch NLLs)."""
    if x.ndim != 2 or x.shape[0] < 2 or not x.is_floating_point():
        raise ValueError("x must contain at least two floating-point state vectors")
    if epochs < 1 or batch_size < 1 or learning_rate <= 0:
        raise ValueError("epochs, batch_size and learning_rate must be positive")
    if num_layers < 1 or hidden_features < 1:
        raise ValueError("num_layers and hidden_features must be positive")

    features = x.shape[1]
    base_density = Gaussian(
        torch.zeros(1, features, device=x.device, dtype=x.dtype),
        torch.eye(features, device=x.device, dtype=x.dtype).unsqueeze(0),
        batch_shape=(1,),
    )
    flow = CompositeDensityModel(
        base_density,
        transform=transform,
        num_layers=num_layers,
        hidden_features=hidden_features,
    ).to(device=x.device, dtype=x.dtype)

    if verbose:
        print("Training state density flow")
    loader = DataLoader(TensorDataset(x), batch_size=batch_size, shuffle=True)
    trainer = Trainer(flow, device=x.device)
    trainer.add_dataset(loader, "states")
    trainer.add_optimizer(
        torch.optim.Adam(flow.parameters(), lr=learning_rate),
        "flow",
    )
    trainer.add_loss_function(loss_fn.mle_loss, "mle", "states")
    flow, _, _ = trainer.train(
        epochs=epochs,
        use_best="mle",
        verbose=verbose,
        clip_grad_norm=grad_clip,
    )
    if flow is None:
        raise RuntimeError("No stable state density flow checkpoint was found.")
    history = [float(entry["mle"]) for entry in trainer.history]
    flow.eval()
    for param in flow.parameters():
        param.requires_grad_(False)
    return flow, history


@dataclass
class BeliefLRFFTrainingResult:
    model: NeuralBeliefLRFF
    input_density: DensityModel
    flow_losses: list[float]
    losses: list[float]
    effective_sample_sizes: list[list[float]]
    rollout_actions: list[torch.Tensor]


def _validate_data(data, model: NeuralBeliefLRFF) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if not isinstance(data, (list, tuple)) or len(data) != 3:
        raise TypeError("data must be a (u, x, xp) tuple of tensors")
    dtype, device = model.dtype_device()
    u, x, xp = (torch.as_tensor(part, device=device, dtype=dtype) for part in data)
    if x.ndim != 2 or xp.shape != x.shape or x.shape[1] != model.features:
        raise ValueError("x and xp must have matching (N, features) shapes")
    if u.ndim != 2 or u.shape != (x.shape[0], model.action_features):
        raise ValueError("u must have shape (N, action_features)")
    if x.shape[0] < 2 or not all(bool(torch.isfinite(a).all()) for a in (u, x, xp)):
        raise ValueError("transition data must have at least two finite samples")
    return u, x, xp


@torch.no_grad()
def importance_weights(
    belief: LinearFF, x: torch.Tensor, log_mu: torch.Tensor, *,
    eval_batch_size: int = 2048,
) -> tuple[torch.Tensor, float]:
    """Globally normalized p(x_i)/mu(x_i), with numerical stability and ESS.

    The weights are normalized over the entire offline dataset, NOT inside
    individual SGD minibatches. The input belief should be unit mass.
    """
    if not isinstance(belief, LinearFF):
        raise TypeError("importance weighting expects a LinearFF belief")
    if eval_batch_size < 1 or log_mu.shape != (x.shape[0],):
        raise ValueError("invalid eval_batch_size or log_mu shape")
    log_p = torch.cat([
        belief.log_density(chunk).reshape(-1)
        for chunk in x.split(eval_batch_size)
    ])
    log_ratio = log_p - log_mu
    if not torch.isfinite(log_ratio).all():
        raise FloatingPointError("importance log ratios must be finite")
    weights = torch.softmax(log_ratio, dim=0)
    ess = float(weights.square().sum().reciprocal().item())
    return weights, ess


def _sample_rollout_actions(
    actions: torch.Tensor, horizon: int,
    rollout_actions: torch.Tensor | Callable[[int], torch.Tensor] | None,
) -> list[torch.Tensor]:
    if rollout_actions is None:
        sampled = actions[torch.randint(actions.shape[0], (horizon,), device=actions.device)]
        return [row for row in sampled]
    if callable(rollout_actions):
        result = [torch.as_tensor(rollout_actions(t), dtype=actions.dtype,
                                  device=actions.device).reshape(-1) for t in range(horizon)]
    else:
        given = torch.as_tensor(rollout_actions, dtype=actions.dtype, device=actions.device)
        if given.shape != (horizon, actions.shape[1]):
            raise ValueError(f"rollout_actions must have shape ({horizon}, {actions.shape[1]})")
        result = list(given)
    if any(row.shape != (actions.shape[1],) for row in result):
        raise ValueError("each rollout action must match action_features")
    return result


def train_neural_belief_lrff(
    initial_belief: LinearFF,
    model: NeuralBeliefLRFF,
    data: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    horizon: int,
    *,
    epochs: int = 20,
    batch_size: int = 128,
    learning_rate: float = 1e-3,
    flow_epochs: int = 20,
    flow_batch_size: int = 256,
    flow_learning_rate: float = 1e-3,
    flow_layers: int = 3,
    flow_hidden_features: int = 32,
    rollout_actions: torch.Tensor | Callable[[int], torch.Tensor] | None = None,
    weight_batch_size: int = 2048,
    min_effective_samples: float = 8.0,
    grad_clip: float | None = 10.0,
    input_density: DensityModel | None = None,
    verbose: bool = False,
) -> BeliefLRFFTrainingResult:
    """Learn controlled belief-conditional dynamics from offline (u, x, xp) data.

    One epoch samples a K-step on-policy rollout (the same action is shared
    across a belief for propagation), computes global importance weights for
    *each* visited belief, and performs shuffled SGD. Each minibatch computes
    K separate conditional likelihoods, each with its own global weights and
    row-specific u_i. The loss is the average across K beliefs. Predictions
    and importance weights are refreshed every epoch, not differentiated through.

    min_effective_samples can skip poorly covered rollout beliefs; if all steps
    are skipped for an epoch, a ValueError explains the coverage issue.
    """
    if not isinstance(model, NeuralBeliefLRFF):
        raise TypeError("model must be NeuralBeliefLRFF")
    if not isinstance(initial_belief, LinearFF) or initial_belief.features != model.features:
        raise TypeError("initial_belief must be a compatible LinearFF")
    if horizon < 1 or epochs < 1 or batch_size < 1 or weight_batch_size < 1:
        raise ValueError("horizon, epochs, and batch sizes must be positive")
    if learning_rate <= 0 or min_effective_samples < 1:
        raise ValueError("learning_rate must be positive and min_effective_samples >= 1")
    u, x, xp = _validate_data(data, model)
    if initial_belief.dtype_device() != model.dtype_device():
        raise ValueError("initial_belief and model must have the same dtype/device")

    if input_density is None:
        input_density, flow_losses = fit_state_density_flow(
            x, epochs=flow_epochs, batch_size=flow_batch_size,
            learning_rate=flow_learning_rate, num_layers=flow_layers,
            hidden_features=flow_hidden_features, grad_clip=grad_clip,
            verbose=verbose,
        )
    else:
        input_density = input_density.to(device=x.device, dtype=x.dtype)
        input_density.eval()
        for p in input_density.parameters():
            p.requires_grad_(False)
        flow_losses = []

    with torch.no_grad():
        log_mu = torch.cat([input_density.log_density(chunk).reshape(-1)
                            for chunk in x.split(weight_batch_size)])
        if not bool(torch.isfinite(log_mu).all()):
            raise FloatingPointError("fitted input-density log probabilities are not finite")

    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    losses: list[float] = []
    ess_history: list[list[float]] = []
    action_history: list[torch.Tensor] = []
    n = x.shape[0]
    for epoch in range(epochs):
        model.eval()
        actions = _sample_rollout_actions(u, horizon, rollout_actions)
        # No graph across earlier steps; subsequent likelihood calculations
        # still differentiate through encoder and all neural transition heads.
        beliefs = []
        with torch.no_grad():
            current = initial_belief
            for action in actions:
                beliefs.append(current)
                current = model.propagate(current, action)
            weights_and_ess = [importance_weights(b, x, log_mu,
                                  eval_batch_size=weight_batch_size) for b in beliefs]
        ess_history.append([ess for _, ess in weights_and_ess])
        active = [(belief, w) for belief, (w, ess) in zip(beliefs, weights_and_ess)
                  if ess >= min_effective_samples]
        if not active:
            raise ValueError("all rollout beliefs have low effective sample size; "
                             "improve dataset coverage or lower min_effective_samples")
        action_history.append(torch.stack(actions).detach().cpu())

        model.train()
        cumulative = 0.0
        loader = DataLoader(TensorDataset(torch.arange(n)), batch_size=batch_size,
                            shuffle=True)
        for (indices,) in loader:
            xb, ub, yb = x[indices], u[indices], xp[indices]
            optimizer.zero_grad(set_to_none=True)
            # N / batch_size is the Horvitz-Thompson correction for uniformly
            # sampled dataset indices, and keeps each SGD step an unbiased
            # estimate of the full (globally normalized) weighted loss.
            per_step = [
                -(weights[indices] * model.log_density(
                    yb, conditioner=xb, action=ub, belief=belief
                )).sum() * (n / indices.numel())
                for belief, weights in active
            ]
            loss = torch.stack(per_step).mean()
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError("conditional likelihood loss is not finite")
            loss.backward()
            if grad_clip is not None:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            # This is an SGD-minibatch estimate, not a full-data evaluation.
            # Weighted aggregation across the once-shuffled epoch estimates
            # the full-data loss before model updates (not exactly after).
            cumulative += float(loss.detach().item()) * (indices.numel() / n)
        losses.append(cumulative)
        if verbose:
            print(f"epoch {epoch+1}/{epochs} | conditional NLL {cumulative:.4f} | "
                  f"ESS {[round(v, 1) for v in ess_history[-1]]}")

    return BeliefLRFFTrainingResult(
        model=model, input_density=input_density, flow_losses=flow_losses,
        losses=losses, effective_sample_sizes=ess_history,
        rollout_actions=action_history,
    )
