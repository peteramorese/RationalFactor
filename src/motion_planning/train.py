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
import time
from typing import Callable

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from motion_planning.mdp import NeuralBeliefLRFF
from normalizing_flow.composite_model import CompositeConditionalModel, CompositeDensityModel
from normalizing_flow.transforms import SeparableAffineTransform
from rational_factor.models.basis_functions import SeparableGaussianBasis
from rational_factor.models.density_model import DensityModel
from rational_factor.models.distributions import Gaussian
from rational_factor.models.factor_forms import LinearFF
import rational_factor.models.loss as loss_fn
from rational_factor.models.parameters import FixedParameters
from rational_factor.models.train import Trainer, TrainingProgressBar, TrainingTimer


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
    model: NeuralBeliefLRFF | CompositeConditionalModel
    input_density: DensityModel
    flow_losses: list[float]
    losses: list[float]
    effective_sample_sizes: list[list[float]]
    rollout_actions: list[torch.Tensor]


def _affine_linear_ff(
    belief: LinearFF, wrap: SeparableAffineTransform, *, inverse: bool = False
) -> LinearFF:
    """Push a separable-Gaussian LinearFF through ``z_i = scale_i x_i + shift_i``."""

    def _map_basis(basis: SeparableGaussianBasis) -> SeparableGaussianBasis:
        mu, std = basis.means_stds()
        scale = wrap.scale.to(device=mu.device, dtype=mu.dtype).view(1, -1, 1)
        shift = wrap.shift.to(device=mu.device, dtype=mu.dtype).view(1, -1, 1)
        abs_scale = scale.abs().clamp_min(torch.finfo(mu.dtype).tiny)
        if inverse:
            return SeparableGaussianBasis(
                FixedParameters((mu - shift) / scale),
                FixedParameters(std / abs_scale),
            )
        return SeparableGaussianBasis(
            FixedParameters(scale * mu + shift),
            FixedParameters(abs_scale * std),
        )

    phi_t = _map_basis(belief.phi)
    psi_t = phi_t if belief.phi is belief.psi else _map_basis(belief.psi)
    return LinearFF(
        FixedParameters(belief.a()),
        phi_t,
        FixedParameters(belief.c()),
        psi_t,
        numerical_tolerance=belief.numerical_tolerance,
        renormalize_h=belief.is_auto_normalized(),
        register_modules=False,
    )


def _inner_belief_lrff(model) -> tuple[NeuralBeliefLRFF, SeparableAffineTransform | None]:
    if isinstance(model, NeuralBeliefLRFF):
        return model, None
    if isinstance(model, CompositeConditionalModel) and isinstance(model.base_density, NeuralBeliefLRFF):
        if not isinstance(model.transform, SeparableAffineTransform):
            raise TypeError("composite NeuralBeliefLRFF wraps must use SeparableAffineTransform")
        return model.base_density, model.transform
    raise TypeError("model must be NeuralBeliefLRFF or a separable-affine CompositeConditionalModel")


def _validate_data(data, model) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if not isinstance(data, (list, tuple)) or len(data) != 3:
        raise TypeError("data must be a (u, x, xp) tuple of tensors")
    inner, _ = _inner_belief_lrff(model)
    dtype, device = inner.dtype_device()
    u, x, xp = (torch.as_tensor(part, device=device, dtype=dtype) for part in data)
    if x.ndim != 2 or xp.shape != x.shape or x.shape[1] != inner.features:
        raise ValueError("x and xp must have matching (N, features) shapes")
    if u.ndim != 2 or u.shape != (x.shape[0], inner.action_features):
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


@torch.no_grad()
def prune_importance_weights(
    weights: torch.Tensor, prune_epsilon: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Drop the largest number of lowest-weight samples with total mass <= prune_epsilon.

    Returns ``(kept_indices, renormalized_weights)`` on the same device/dtype as
    ``weights``, with ``renormalized_weights.sum() == 1``.
    """
    if not (0.0 <= prune_epsilon < 1.0):
        raise ValueError("prune_epsilon must be in [0, 1)")
    n = weights.numel()
    if prune_epsilon == 0.0:
        return torch.arange(n, device=weights.device), weights
    sorted_w, sorted_idx = torch.sort(weights)
    cum_w = torch.cumsum(sorted_w, dim=0)
    n_drop = min(int((cum_w <= prune_epsilon).sum().item()), n - 1)
    kept_idx = sorted_idx[n_drop:]
    kept_w = sorted_w[n_drop:]
    kept_w = kept_w / kept_w.sum()
    return kept_idx, kept_w


@torch.no_grad()
def threshold_importance_weights(
    weights: torch.Tensor, threshold: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Keep all samples with ``weights >= threshold`` and renormalize (O(N), no sort).

    Falls back to the highest-weight sample if no sample meets ``threshold``.
    """
    if not (0.0 <= threshold < 1.0):
        raise ValueError("weight_threshold must be in [0, 1)")
    kept_idx = torch.nonzero(weights >= threshold, as_tuple=False).reshape(-1)
    if kept_idx.numel() == 0:
        kept_idx = weights.argmax().reshape(1)
    kept_w = weights[kept_idx]
    kept_w = kept_w / kept_w.sum()
    return kept_idx, kept_w


def _sample_rollout_actions(
    actions: torch.Tensor, horizon: int,
    rollout_actions: torch.Tensor | Callable[[int], torch.Tensor] | None,
    n_rollouts: int = 1,
) -> list[list[torch.Tensor]]:
    if rollout_actions is None:
        sampled = actions[torch.randint(
            actions.shape[0], (n_rollouts, horizon), device=actions.device
        )]
        return [[row for row in traj] for traj in sampled]
    if callable(rollout_actions):
        trajs = []
        for _ in range(n_rollouts):
            traj = [
                torch.as_tensor(rollout_actions(t), dtype=actions.dtype,
                                device=actions.device).reshape(-1)
                for t in range(horizon)
            ]
            if any(row.shape != (actions.shape[1],) for row in traj):
                raise ValueError("each rollout action must match action_features")
            trajs.append(traj)
        return trajs
    given = torch.as_tensor(rollout_actions, dtype=actions.dtype, device=actions.device)
    if given.shape == (horizon, actions.shape[1]):
        return [list(given) for _ in range(n_rollouts)]
    if given.shape == (n_rollouts, horizon, actions.shape[1]):
        return [list(traj) for traj in given]
    raise ValueError(
        f"rollout_actions must have shape ({horizon}, {actions.shape[1]}) "
        f"or ({n_rollouts}, {horizon}, {actions.shape[1]})"
    )


class NeuralBeliefLRFFTrainer:
    """On-policy, importance-weighted conditional MLE trainer for :class:`NeuralBeliefLRFF`.

    Fits (or reuses) an input-state density model ``mu(x)`` at initialization,
    precomputes initial-belief importance weights, and trains ``model`` over
    multi-step on-policy rollouts with optional particle pruning, horizon
    curriculum, ``AdamW`` weight decay, cosine learning-rate annealing, and
    :class:`TrainingTimer` / :class:`TrainingProgressBar` progress reporting.
    """

    def __init__(
        self,
        initial_belief: LinearFF,
        model: NeuralBeliefLRFF | CompositeConditionalModel,
        data: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        horizon: int,
        *,
        prune_epsilon: float = 0.0,
        weight_threshold: float | None = None,
        importance_resampling: bool = False,
        reweight_every: int = 1,
        flow_epochs: int = 20,
        flow_batch_size: int = 256,
        flow_learning_rate: float = 1e-3,
        flow_layers: int = 3,
        flow_hidden_features: int = 32,
        weight_batch_size: int = 2048,
        min_effective_samples: float = 8.0,
        grad_clip: float | None = 10.0,
        input_density: DensityModel | None = None,
        verbose: bool = False,
    ):
        inner, wrap = _inner_belief_lrff(model)
        if not isinstance(initial_belief, LinearFF) or initial_belief.features != inner.features:
            raise TypeError("initial_belief must be a compatible LinearFF")
        if horizon < 1 or weight_batch_size < 1:
            raise ValueError("horizon and weight_batch_size must be positive")
        if min_effective_samples < 1:
            raise ValueError("min_effective_samples must be >= 1")
        if not (0.0 <= prune_epsilon < 1.0):
            raise ValueError("prune_epsilon must be in [0, 1)")
        if weight_threshold is not None and not (0.0 <= weight_threshold < 1.0):
            raise ValueError("weight_threshold must be in [0, 1)")
        if reweight_every < 0:
            raise ValueError("reweight_every must be nonnegative")
        u, x, xp = _validate_data(data, model)
        if initial_belief.dtype_device() != inner.dtype_device():
            raise ValueError("initial_belief and model must have the same dtype/device")

        self.initial_belief = initial_belief
        self.model = model
        self.inner = inner
        self.wrap = wrap
        self.u, self.x, self.xp = u, x, xp
        self.horizon = horizon
        self.prune_epsilon = prune_epsilon
        self.weight_threshold = weight_threshold
        self.importance_resampling = bool(importance_resampling)
        self.reweight_every = int(reweight_every)
        self.weight_batch_size = weight_batch_size
        self.min_effective_samples = min_effective_samples
        self.grad_clip = grad_clip
        self.verbose = verbose
        self.training_timer: TrainingTimer | None = None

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

        self.input_density = input_density
        self.flow_losses = flow_losses

        with torch.no_grad():
            self._log_mu = torch.cat([
                input_density.log_density(chunk).reshape(-1)
                for chunk in x.split(weight_batch_size)
            ])
            if not bool(torch.isfinite(self._log_mu).all()):
                raise FloatingPointError("fitted input-density log probabilities are not finite")
            self._init_weights, self._init_ess = importance_weights(
                initial_belief, x, self._log_mu, eval_batch_size=weight_batch_size
            )
            self._refresh_init_filtered()

    def _filter_weights(self, weights: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor]:
        if self.weight_threshold is not None:
            return threshold_importance_weights(weights, self.weight_threshold)
        if self.prune_epsilon > 0.0:
            return prune_importance_weights(weights, self.prune_epsilon)
        return None, weights

    def _refresh_init_filtered(self) -> None:
        self._init_kept_idx, self._init_kept_w = self._filter_weights(self._init_weights)

    def set_importance_resampling(self, enabled: bool = True) -> "NeuralBeliefLRFFTrainer":
        """Toggle importance resampling (multinomial draws with uniform minibatch weights)."""
        self.importance_resampling = bool(enabled)
        return self

    def set_weight_threshold(self, threshold: float | None = None) -> "NeuralBeliefLRFFTrainer":
        """Set hard importance-weight threshold and reweight (None disables)."""
        if threshold is not None and not (0.0 <= threshold < 1.0):
            raise ValueError("weight_threshold must be in [0, 1)")
        self.weight_threshold = threshold
        self._refresh_init_filtered()
        return self

    def set_reweight_every(self, steps: int = 1) -> "NeuralBeliefLRFFTrainer":
        """Set rollout/reweight interval in optimizer steps (0 = once per epoch)."""
        if steps < 0:
            raise ValueError("reweight_every must be nonnegative")
        self.reweight_every = int(steps)
        return self

    def _should_reweight(self, step: int) -> bool:
        return step == 0 or (self.reweight_every > 0 and step % self.reweight_every == 0)

    def _rollout_and_reweight(
        self,
        all_actions: list[list[torch.Tensor]],
        active_horizon: int,
    ) -> tuple[list[tuple[LinearFF, torch.Tensor | None, torch.Tensor, int]], int, list[float]]:
        self.model.eval()
        step_ess: list[float] = []
        active: list[tuple[LinearFF, torch.Tensor | None, torch.Tensor, int]] = []
        init_active_count = 0
        with torch.no_grad():
            for actions in all_actions:
                current = self.initial_belief
                for step_idx in range(active_horizon):
                    if step_idx == 0:
                        step_ess.append(self._init_ess)
                        if self._init_ess >= self.min_effective_samples:
                            init_active_count += 1
                    else:
                        w, ess = importance_weights(
                            current, self.x, self._log_mu,
                            eval_batch_size=self.weight_batch_size,
                        )
                        step_ess.append(ess)
                        if ess >= self.min_effective_samples:
                            kept_idx, kept_w = self._filter_weights(w)
                            active.append((current, kept_idx, kept_w, 1))
                    if step_idx + 1 < active_horizon:
                        if self.wrap is None:
                            current = self.inner.propagate(current, actions[step_idx])
                        else:
                            current = _affine_linear_ff(
                                self.inner.propagate(
                                    _affine_linear_ff(current, self.wrap), actions[step_idx]
                                ),
                                self.wrap,
                                inverse=True,
                            )

        if init_active_count > 0:
            active.insert(
                0, (self.initial_belief, self._init_kept_idx, self._init_kept_w, init_active_count)
            )
        total_active = sum(mult for _, _, _, mult in active)
        if total_active == 0:
            raise ValueError(
                "all rollout beliefs have low effective sample size; "
                "improve dataset coverage or lower min_effective_samples"
            )
        return active, total_active, step_ess

    def _step_optimizer(self, optimizer: torch.optim.Optimizer, batch_loss: torch.Tensor) -> None:
        if not bool(torch.isfinite(batch_loss)):
            raise FloatingPointError("conditional likelihood loss is not finite")
        if self.grad_clip is not None:
            nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
        optimizer.step()

    def _loss_step(
        self,
        active: list[tuple[LinearFF, torch.Tensor | None, torch.Tensor, int]],
        total_active: int,
        per_belief_idx: list[torch.Tensor],
        per_belief_w: list[torch.Tensor],
        optimizer: torch.optim.Optimizer,
    ) -> torch.Tensor:
        """Compute and backprop weighted conditional NLL across active beliefs."""
        self.model.train()
        optimizer.zero_grad(set_to_none=True)
        device, dtype = self.x.device, self.x.dtype
        batch_loss_val = torch.zeros((), device=device, dtype=dtype)
        for (belief, _, _, _), idx, w in zip(active, per_belief_idx, per_belief_w):
            belief_in = belief if self.wrap is None else _affine_linear_ff(belief, self.wrap)
            step_loss = -(w * self.model.log_density(
                self.xp[idx], conditioner=self.x[idx], action=self.u[idx], belief=belief_in,
            )).sum()
            step_loss.backward()
            batch_loss_val = batch_loss_val + step_loss.detach()
        self._step_optimizer(optimizer, batch_loss_val)
        return batch_loss_val

    def _train_epoch_full(
        self,
        all_actions: list[list[torch.Tensor]],
        active_horizon: int,
        batch_size: int,
        optimizer: torch.optim.Optimizer,
    ) -> tuple[float, list[float]]:
        n = self.x.shape[0]
        device, dtype = self.x.device, self.x.dtype
        cumulative_loss = torch.zeros((), device=device, dtype=dtype)
        active: list[tuple[LinearFF, torch.Tensor | None, torch.Tensor, int]] = []
        total_active = 0
        last_ess: list[float] = []
        batches = torch.randperm(n, device=device).split(batch_size)
        for step, indices in enumerate(batches):
            if self._should_reweight(step):
                active, total_active, last_ess = self._rollout_and_reweight(all_actions, active_horizon)
            ht_factor = n / indices.numel()
            per_idx = [indices for _ in active]
            per_w = [
                weights[indices] * (ht_factor * (mult / total_active))
                for _, _, weights, mult in active
            ]
            batch_loss = self._loss_step(active, total_active, per_idx, per_w, optimizer)
            cumulative_loss = cumulative_loss + batch_loss * (indices.numel() / n)
        return float(cumulative_loss.item()), last_ess

    def _train_epoch_filtered(
        self,
        all_actions: list[list[torch.Tensor]],
        active_horizon: int,
        batch_size: int,
        optimizer: torch.optim.Optimizer,
    ) -> tuple[float, list[float]]:
        device, dtype = self.x.device, self.x.dtype
        cumulative_loss = torch.zeros((), device=device, dtype=dtype)
        active, total_active, last_ess = self._rollout_and_reweight(all_actions, active_horizon)
        n_steps = max((kept_idx.numel() + batch_size - 1) // batch_size
                      for _, kept_idx, _, _ in active)
        for step in range(n_steps):
            if step > 0 and self._should_reweight(step):
                active, total_active, last_ess = self._rollout_and_reweight(all_actions, active_horizon)
            per_idx: list[torch.Tensor] = []
            per_w: list[torch.Tensor] = []
            for _, kept_idx, kept_w, mult in active:
                n_kept = kept_idx.numel()
                if n_kept <= batch_size:
                    idx, w_sub = kept_idx, kept_w
                else:
                    sub = torch.randperm(n_kept, device=device)[:batch_size]
                    idx, w_sub = kept_idx[sub], kept_w[sub]
                scale = (n_kept / idx.numel()) * (mult / total_active)
                per_idx.append(idx)
                per_w.append(w_sub * scale)
            batch_loss = self._loss_step(active, total_active, per_idx, per_w, optimizer)
            cumulative_loss = cumulative_loss + batch_loss / n_steps
        return float(cumulative_loss.item()), last_ess

    def _train_epoch_resampled(
        self,
        all_actions: list[list[torch.Tensor]],
        active_horizon: int,
        batch_size: int,
        optimizer: torch.optim.Optimizer,
    ) -> tuple[float, list[float]]:
        device, dtype = self.x.device, self.x.dtype
        cumulative_loss = torch.zeros((), device=device, dtype=dtype)
        active, total_active, last_ess = self._rollout_and_reweight(all_actions, active_horizon)
        n_pool = max(
            (kept_idx.numel() if kept_idx is not None else w.numel())
            for _, kept_idx, w, _ in active
        )
        n_steps = max(1, (n_pool + batch_size - 1) // batch_size)
        for step in range(n_steps):
            if step > 0 and self._should_reweight(step):
                active, total_active, last_ess = self._rollout_and_reweight(all_actions, active_horizon)
            per_idx: list[torch.Tensor] = []
            per_w: list[torch.Tensor] = []
            for _, kept_idx, weights, mult in active:
                drawn = torch.multinomial(weights, batch_size, replacement=True)
                idx = kept_idx[drawn] if kept_idx is not None else drawn
                w_unif = torch.full(
                    (batch_size,), (mult / total_active) / batch_size,
                    device=device, dtype=dtype,
                )
                per_idx.append(idx)
                per_w.append(w_unif)
            batch_loss = self._loss_step(active, total_active, per_idx, per_w, optimizer)
            cumulative_loss = cumulative_loss + batch_loss / n_steps
        return float(cumulative_loss.item()), last_ess

    def train(
        self,
        *,
        epochs: int = 20,
        batch_size: int = 128,
        learning_rate: float = 1e-3,
        weight_decay: float = 0.0,
        cosine_lr: bool = False,
        lr_min_factor: float = 0.05,
        curriculum_fraction: float = 0.0,
        n_rollouts: int = 1,
        resample_every: int = 1,
        rollout_actions: torch.Tensor | Callable[[int], torch.Tensor] | None = None,
        verbose: bool | None = None,
    ) -> BeliefLRFFTrainingResult:
        if epochs < 1 or batch_size < 1 or n_rollouts < 1 or resample_every < 1:
            raise ValueError("epochs, batch_size, n_rollouts, and resample_every must be positive")
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if weight_decay < 0.0:
            raise ValueError("weight_decay must be nonnegative")
        if not (0.0 < lr_min_factor <= 1.0):
            raise ValueError("lr_min_factor must be in (0, 1]")
        if not (0.0 <= curriculum_fraction < 1.0):
            raise ValueError("curriculum_fraction must be in [0, 1)")

        is_verbose = self.verbose if verbose is None else verbose
        optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=learning_rate, weight_decay=weight_decay
        )
        scheduler = (
            torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=epochs, eta_min=learning_rate * lr_min_factor
            )
            if cosine_lr else None
        )
        progress_bar = TrainingProgressBar() if is_verbose else None
        self.training_timer = TrainingTimer(n_groups=1, iterations=epochs, epochs_per_group=[1])
        self.training_timer.initialize()
        start = time.monotonic()

        losses: list[float] = []
        ess_history: list[list[float]] = []
        action_history: list[torch.Tensor] = []
        all_actions: list[list[torch.Tensor]] = []
        current_actions: torch.Tensor | None = None
        ramp_epochs = max(1, int(curriculum_fraction * epochs)) if curriculum_fraction > 0.0 else 0

        for epoch in range(epochs):
            epoch_start = time.monotonic()
            if ramp_epochs > 0 and self.horizon > 1:
                active_horizon = min(
                    self.horizon, 1 + (epoch * (self.horizon - 1)) // ramp_epochs
                )
            else:
                active_horizon = self.horizon

            resampled = (epoch % resample_every == 0)
            if resampled:
                all_actions = _sample_rollout_actions(
                    self.u, self.horizon, rollout_actions, n_rollouts=n_rollouts
                )
                stacked_actions = torch.stack([torch.stack(a) for a in all_actions]).detach().cpu()
                current_actions = stacked_actions[0] if n_rollouts == 1 else stacked_actions

            action_history.append(current_actions)
            if self.importance_resampling:
                cumulative, last_ess = self._train_epoch_resampled(
                    all_actions, active_horizon, batch_size, optimizer
                )
            elif self.weight_threshold is not None or self.prune_epsilon > 0.0:
                cumulative, last_ess = self._train_epoch_filtered(
                    all_actions, active_horizon, batch_size, optimizer
                )
            else:
                cumulative, last_ess = self._train_epoch_full(
                    all_actions, active_horizon, batch_size, optimizer
                )

            if scheduler is not None:
                scheduler.step()

            epoch_elapsed = time.monotonic() - epoch_start
            self.training_timer.update_epoch(epoch_elapsed)

            ess_history.append(last_ess)
            losses.append(cumulative)
            if progress_bar is not None:
                ess_avg = sum(last_ess) / len(last_ess)
                ess_min = min(last_ess)
                tag = " [resampled]" if resampled else ""
                h_tag = f" | H={active_horizon}/{self.horizon}" if ramp_epochs > 0 else ""
                progress_bar.log_epoch(
                    f"epoch {epoch+1}/{epochs}{tag}{h_tag} | conditional NLL {cumulative:.4f} | "
                    f"ESS avg={ess_avg:.1f} min={ess_min:.1f} | time:{epoch_elapsed:.2f}s",
                    self.training_timer,
                )
            self.training_timer.update_iteration()

        if is_verbose:
            elapsed = time.monotonic() - start
            print(f"Completed in {elapsed:.2f}s; final conditional NLL: {losses[-1]:.4f}")

        return BeliefLRFFTrainingResult(
            model=self.model, input_density=self.input_density, flow_losses=self.flow_losses,
            losses=losses, effective_sample_sizes=ess_history,
            rollout_actions=action_history,
        )


def train_neural_belief_lrff(
    initial_belief: LinearFF,
    model: NeuralBeliefLRFF | CompositeConditionalModel,
    data: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    horizon: int,
    *,
    epochs: int = 20,
    batch_size: int = 128,
    learning_rate: float = 1e-3,
    weight_decay: float = 0.0,
    cosine_lr: bool = False,
    lr_min_factor: float = 0.05,
    curriculum_fraction: float = 0.0,
    n_rollouts: int = 1,
    resample_every: int = 1,
    prune_epsilon: float = 0.0,
    weight_threshold: float | None = None,
    importance_resampling: bool = False,
    reweight_every: int = 1,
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

    Convenience wrapper around :class:`NeuralBeliefLRFFTrainer`.
    """
    trainer = NeuralBeliefLRFFTrainer(
        initial_belief,
        model,
        data,
        horizon,
        prune_epsilon=prune_epsilon,
        weight_threshold=weight_threshold,
        importance_resampling=importance_resampling,
        reweight_every=reweight_every,
        flow_epochs=flow_epochs,
        flow_batch_size=flow_batch_size,
        flow_learning_rate=flow_learning_rate,
        flow_layers=flow_layers,
        flow_hidden_features=flow_hidden_features,
        weight_batch_size=weight_batch_size,
        min_effective_samples=min_effective_samples,
        grad_clip=grad_clip,
        input_density=input_density,
        verbose=verbose,
    )
    return trainer.train(
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        cosine_lr=cosine_lr,
        lr_min_factor=lr_min_factor,
        curriculum_fraction=curriculum_fraction,
        n_rollouts=n_rollouts,
        resample_every=resample_every,
        rollout_actions=rollout_actions,
        verbose=verbose,
    )
