"""Shared MDP interface and action-conditioned basis utilities."""

from __future__ import annotations

import torch

from rational_factor.models.basis_functions import Basis, BetaBasis, GaussianKernelBasis, SeparableGaussianBasis
from rational_factor.models.density_model import DensityModel, MarkovTransitionModel
from rational_factor.models.parameters import FixedParameters, NeuralParameters
from rational_factor.tools.set import Hyperrectangle


class MarkovDecisionProcess(MarkovTransitionModel):
    def __init__(self, features: int, action_features: int, batch_shape: tuple[int, ...] = (1,)):
        super().__init__(features, batch_shape)
        self.action_features = action_features

    def propagate(self, belief: DensityModel, action: torch.Tensor) -> DensityModel:
        """Return the next-step belief; iterate by calling this again."""
        raise NotImplementedError("propagate not implemented")

    def propagate_set(self, belief: DensityModel, action: torch.Tensor, set: Hyperrectangle) -> DensityModel:
        raise NotImplementedError("propagate_set not implemented")

    def propagate_set_complement(self, belief: DensityModel, action: torch.Tensor, set: Hyperrectangle) -> DensityModel:
        raise NotImplementedError("propagate_set_complement not implemented")

    def propagate_set_difference(
        self,
        belief: DensityModel,
        action: torch.Tensor,
        include: Hyperrectangle,
        exclude: Hyperrectangle,
    ) -> DensityModel:
        """Propagate mass within ``include`` and outside ``exclude``."""
        raise NotImplementedError("propagate_set_difference not implemented")


def _batched_action(action: torch.Tensor, action_features: int) -> torch.Tensor:
    """Normalize ``action`` to shape ``(1, action_features)`` for a single MDP step."""
    action = torch.as_tensor(action)
    if action.shape == (action_features,):
        action = action.unsqueeze(0)
    if action.ndim != 2 or action.shape[-1] != action_features:
        raise ValueError(
            f"action must have shape ({action_features},) or (1, {action_features}), "
            f"got {tuple(action.shape)}"
        )
    if action.shape[0] != 1:
        raise ValueError(
            f"propagate currently supports a single action (leading batch 1), "
            f"got {action.shape[0]}"
        )
    return action


def _basis_at_context(basis: Basis, **context: torch.Tensor) -> Basis:
    """Materialize context-dependent basis params as FixedParameters (keep autograd).

    Neural ``psi`` needs ``action`` at call time; the next ``LinearFF`` /
    ``QuadraticFF`` must evaluate without that context. Same pattern as wrapping
    propagated coefficients in ``FixedParameters(cp)``: store the evaluated
    tensors (still attached to the controller graph), do not ``detach``.
    Static (non-neural) bases are returned directly.
    """
    if not any(
        isinstance(m, NeuralParameters)
        for p in basis.params()
        for m in p.parameter_modules()
    ):
        return basis
    materialized = []
    for p in basis.params():
        vals = p(**context)
        # Unbatched action yields intrinsic shape only; restore ensemble leading 1.
        if vals.shape == tuple(p.shape()):
            vals = vals.unsqueeze(0)
        if vals.shape[0] != 1:
            raise ValueError(
                f"basis_at_context expects a single context batch, got leading size {vals.shape[0]}"
            )
        materialized.append(FixedParameters(vals))

    cls = type(basis)
    if cls is SeparableGaussianBasis:
        return SeparableGaussianBasis(materialized[0], materialized[1])
    if cls is GaussianKernelBasis:
        return GaussianKernelBasis(materialized[0], materialized[1])
    if cls is BetaBasis:
        return BetaBasis(materialized[0], materialized[1], eps=getattr(basis, "eps", 1e-6))
    raise TypeError(
        f"cannot materialize action-conditioned basis of type {cls.__name__}; "
        "expected SeparableGaussianBasis, GaussianKernelBasis, or BetaBasis"
    )


