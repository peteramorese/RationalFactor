"""Action-conditioned quadratic RFF."""

from __future__ import annotations

import torch

from rational_factor.models.basis_functions import Basis
from rational_factor.models.density_model import DensityModel
from rational_factor.models.factor_forms import QuadraticFF, QuadraticRFF
from rational_factor.models.parameters import DenseMatrixParameters, FixedParameters, NeuralParameters, Parameters
from rational_factor.models.structured_matrices import DenseMatrix, as_matrix
from rational_factor.tools.set import Hyperrectangle

from .common import MarkovDecisionProcess, _batched_action, _basis_at_context


class NeuralActionQRFF(MarkovDecisionProcess, QuadraticRFF):
    """QuadraticRFF with action-conditioned ``LQ0`` (and typically action-conditioned ``psi``).

    ``LA`` / ``phi`` are static. ``psi`` is supplied by the caller; ``LQ0`` is an
    action MLP. Context flows into ``Omega22`` / normalization during
    ``log_density`` and ``propagate``.
    """

    def __init__(
        self,
        LA: Parameters,
        phi: Basis,
        psi: Basis,
        action_features: int,
        numerical_tolerance: float = 1e-20,
        pd_jitter: float = 1e-6,
        register_modules: bool = True,
        hidden_features: int = 128,
        num_hidden_layers: int = 2,
        activation=torch.nn.Tanh,
        zero_init_last: bool = False,
        positive: bool = False,
    ):
        batch_size = phi.batch_size()
        mn = phi.n_basis_functions() * psi.n_basis_functions()
        out_features = (mn, mn) if batch_size == 1 else (batch_size, mn, mn)
        LQ0 = DenseMatrixParameters(
            NeuralParameters(
                in_features=action_features,
                out_features=out_features,
                batch_shape=(batch_size,),
                context_key="action",
                hidden_features=hidden_features,
                num_hidden_layers=num_hidden_layers,
                activation=activation,
                zero_init_last=zero_init_last,
                positive=positive,
            )
        )
        QuadraticRFF.__init__(
            self,
            LA,
            phi,
            psi,
            LQ0,
            numerical_tolerance=numerical_tolerance,
            pd_jitter=pd_jitter,
            register_modules=register_modules,
        )
        self.action_features = action_features

    def log_density(
        self,
        xp: torch.Tensor,
        *,
        conditioner: torch.Tensor,
        action: torch.Tensor,
        **context: torch.Tensor,
    ):
        return QuadraticRFF.log_density(
            self, xp, conditioner=conditioner, action=action, **context
        )

    def propagate(self, belief: DensityModel, action: torch.Tensor) -> QuadraticFF:
        r"""One-step QuadraticFF propagation at a fixed action.

        Uses ``get_normalization(action=...)`` so ``T`` / ``Q0`` match the
        action-conditioned gram, then returns a QuadraticFF with the same
        ``LA`` / ``phi`` and ``psi`` materialized at ``action`` (autograd retained).
        """
        if not isinstance(belief, QuadraticFF):
            raise TypeError(
                "NeuralActionQRFF.propagate expects QuadraticFF, got "
                f"{type(belief).__name__}"
            )
        if belief.LA is not self.LA or belief.phi is not self.phi:
            raise ValueError(
                "belief must share LA and phi with transition (use QuadraticFF.from_rff)"
            )
        action = _batched_action(action, self.action_features)
        action = action.to(dtype=self.dtype_device()[0], device=self.dtype_device()[1])

        _, _, Q0, _, T = self.get_normalization(action=action)
        V = belief.get_V()
        if belief.is_auto_normalized():
            Z = belief.norm_constant()
            V = DenseMatrix(V.to_dense() * Z[..., None, None])

        # Omega22 between RFF input basis and belief basis for transition
        Omega22_transition = as_matrix(self.phi.Omega22(belief.psi))

        Vnext = self._propagate_V(Q0, T, Omega22_transition, V)

        psi_next = _basis_at_context(self.psi, action=action)
        return QuadraticFF(
            self.LA,
            self.phi,
            None,
            psi_next,
            V_fixed=FixedParameters(Vnext.to_dense()),
            numerical_tolerance=belief.numerical_tolerance,
            pd_jitter=self.pd_jitter,
            renormalize_h=False,
            register_modules=False,
        )

    def propagate_set(
        self, belief: DensityModel, action: torch.Tensor, set: Hyperrectangle
    ) -> QuadraticFF:
        if not isinstance(belief, QuadraticFF):
            raise TypeError(
                "NeuralActionQRFF.propagate_set expects QuadraticFF, got "
                f"{type(belief).__name__}"
            )
        if belief.LA is not self.LA or belief.phi is not self.phi:
            raise ValueError(
                "belief must share LA and phi with transition (use QuadraticFF.from_rff)"
            )
        action = _batched_action(action, self.action_features)
        action = action.to(dtype=self.dtype_device()[0], device=self.dtype_device()[1])

        _, _, Q0, _, T = self.get_normalization(action=action)
        V = belief.get_V()
        if belief.is_auto_normalized():
            Z = belief.norm_constant()
            V = DenseMatrix(V.to_dense() * Z[..., None, None])

        # Omega22 restricted to the set
        Omega22_set_transition = as_matrix(self.phi.Omega22(belief.psi, domain=set))

        set_prop_V = self._propagate_V(Q0, T, Omega22_set_transition, V)
        Vnext = set_prop_V.to_dense().sum(dim=0)

        psi_next = _basis_at_context(self.psi, action=action)
        return QuadraticFF(
            self.LA,
            self.phi,
            None,
            psi_next,
            V_fixed=FixedParameters(Vnext),
            numerical_tolerance=belief.numerical_tolerance,
            pd_jitter=self.pd_jitter,
            renormalize_h=False,
            register_modules=False,
        )

    def propagate_set_complement(
        self, belief: DensityModel, action: torch.Tensor, set: Hyperrectangle
    ) -> QuadraticFF:
        if not isinstance(belief, QuadraticFF):
            raise TypeError(
                "NeuralActionQRFF.propagate_set_complement expects QuadraticFF, got "
                f"{type(belief).__name__}"
            )
        if belief.LA is not self.LA or belief.phi is not self.phi:
            raise ValueError(
                "belief must share LA and phi with transition (use QuadraticFF.from_rff)"
            )
        full_prop = self.propagate(belief, action)
        set_prop = self.propagate_set(belief, action, set)
        Vnext = full_prop.get_V().to_dense() - set_prop.get_V().to_dense()
        return QuadraticFF(
            self.LA,
            self.phi,
            None,
            full_prop.psi,
            V_fixed=FixedParameters(Vnext),
            numerical_tolerance=belief.numerical_tolerance,
            pd_jitter=self.pd_jitter,
            renormalize_h=False,
            register_modules=False,
        )

    def propagate_set_difference(
        self,
        belief: DensityModel,
        action: torch.Tensor,
        include: Hyperrectangle,
        exclude: Hyperrectangle,
    ) -> QuadraticFF:
        if not isinstance(belief, QuadraticFF):
            raise TypeError(
                "NeuralActionQRFF.propagate_set_difference expects QuadraticFF, got "
                f"{type(belief).__name__}"
            )
        if belief.LA is not self.LA or belief.phi is not self.phi:
            raise ValueError(
                "belief must share LA and phi with transition (use QuadraticFF.from_rff)"
            )
        include_prop = self.propagate_set(belief, action, include)
        exclude_prop = self.propagate_set(belief, action, include.intersection(exclude))
        Vnext = include_prop.get_V().to_dense() - exclude_prop.get_V().to_dense()
        return QuadraticFF(
            self.LA,
            self.phi,
            None,
            include_prop.psi,
            V_fixed=FixedParameters(Vnext),
            numerical_tolerance=belief.numerical_tolerance,
            pd_jitter=self.pd_jitter,
            renormalize_h=False,
            register_modules=False,
        )
