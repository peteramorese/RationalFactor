"""Action-conditioned linear RFF."""

from __future__ import annotations

import torch

from rational_factor.models.basis_functions import Basis
from rational_factor.models.density_model import DensityModel
from rational_factor.models.factor_forms import LinearFF, LinearRFF
from rational_factor.models.parameters import FixedParameters, NeuralParameters, Parameters, RowStochasticDenseMatrixParameters
from rational_factor.models.structured_matrices import as_matrix
from rational_factor.models.structured_vectors import as_vector
from rational_factor.tools.set import Hyperrectangle

from .common import MarkovDecisionProcess, _batched_action, _basis_at_context


class NeuralActionLRFF(MarkovDecisionProcess, LinearRFF):
    """LinearRFF with action-conditioned ``B`` (and typically action-conditioned ``psi``).

    ``a`` / ``phi`` are static. ``psi`` is supplied by the caller (usually a
    SeparableGaussianBasis whose parameters are :class:`NeuralParameters`). ``B`` is an
    action MLP. ``log_density`` / ``propagate`` pass ``action`` so ``Omega2``,
    ``psi``, and ``B`` are evaluated at that action while ``a`` / ``phi`` broadcast.
    """

    def __init__(
        self,
        a: Parameters,
        phi: Basis,
        psi: Basis,
        action_features: int,
        numerical_tolerance: float = 1e-20,
        register_modules: bool = True,
        hidden_features: int = 128,
        num_hidden_layers: int = 2,
        activation=torch.nn.Tanh,
        zero_init_last: bool = False,
        positive: bool = False,
    ):
        del positive  # row-stochastic B uses softmax; kept for call-site compat
        batch_size = phi.batch_size()
        n_basis = phi.n_basis_functions()
        out_features = (
            (n_basis, n_basis) if batch_size == 1 else (batch_size, n_basis, n_basis)
        )
        B = RowStochasticDenseMatrixParameters(
            NeuralParameters(
                in_features=action_features,
                out_features=out_features,
                batch_shape=(batch_size,),
                context_key="action",
                hidden_features=hidden_features,
                num_hidden_layers=num_hidden_layers,
                activation=activation,
                zero_init_last=zero_init_last,
                positive=False,
            )
        )
        LinearRFF.__init__(
            self,
            a,
            phi,
            psi,
            B,
            numerical_tolerance=numerical_tolerance,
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
        return LinearRFF.log_density(
            self, xp, conditioner=conditioner, action=action, **context
        )

    def propagate(self, belief: DensityModel, action: torch.Tensor) -> LinearFF:
        r"""One-step LinearFF propagation at a fixed action.

        Instantiates ``B(action)`` and ``Omega2(psi(action), phi)``, updates
        coefficients, and returns a LinearFF that reuses ``a`` / ``phi`` with
        ``psi`` materialized at ``action`` (autograd retained).
        """
        if not isinstance(belief, LinearFF):
            raise TypeError(
                "NeuralActionLRFF.propagate expects a LinearFF belief, got "
                f"{type(belief).__name__}"
            )
        action = _batched_action(action, self.action_features)
        action = action.to(dtype=self.dtype_device()[0], device=self.dtype_device()[1])

        tol = self.numerical_tolerance
        a = as_vector(self.a(), numerical_tolerance=tol)
        B = as_matrix(self.B(action=action))
        c = as_vector(belief.c(), numerical_tolerance=tol)
        if belief.is_auto_normalized():
            c = belief.norm_constant() * c

        # Omega2 between RFF bases used for normalization (at action)
        Omega2_normalization = as_matrix(self.psi.Omega2(self.phi, action=action))

        # Omega2 between RFF input basis and belief basis for transition
        Omega2_transition = as_matrix(belief.psi.Omega2(self.phi))

        cp = self._propagate_c(B, Omega2_normalization, Omega2_transition, a, c)

        psi_next = _basis_at_context(self.psi, action=action)
        return LinearFF(
            self.a,
            self.phi,
            FixedParameters(cp.to_dense()),
            psi_next,
            numerical_tolerance=belief.numerical_tolerance,
            renormalize_h=False,
            register_modules=False,
        )

    def propagate_set(
        self, belief: DensityModel, action: torch.Tensor, set: Hyperrectangle
    ) -> LinearFF:
        if not isinstance(belief, LinearFF):
            raise TypeError(
                "NeuralActionLRFF.propagate_set expects a LinearFF belief, got "
                f"{type(belief).__name__}"
            )
        action = _batched_action(action, self.action_features)
        action = action.to(dtype=self.dtype_device()[0], device=self.dtype_device()[1])

        tol = self.numerical_tolerance
        a = as_vector(self.a(), numerical_tolerance=tol)
        B = as_matrix(self.B(action=action))
        c = as_vector(belief.c(), numerical_tolerance=tol)
        if belief.is_auto_normalized():
            c = belief.norm_constant() * c

        # Omega2 between RFF bases used for normalization (at action)
        Omega2_normalization = as_matrix(self.psi.Omega2(self.phi, action=action))

        # Omega2 restricted to the set
        Omega2_set_transition = as_matrix(belief.psi.Omega2(self.phi, domain=set))

        set_prop_cp = self._propagate_c(B, Omega2_normalization, Omega2_set_transition, a, c)
        cp = set_prop_cp.to_dense().sum(dim=0)

        psi_next = _basis_at_context(self.psi, action=action)
        return LinearFF(
            self.a,
            self.phi,
            FixedParameters(cp),
            psi_next,
            numerical_tolerance=belief.numerical_tolerance,
            renormalize_h=False,
            register_modules=False,
        )

    def propagate_set_complement(
        self, belief: DensityModel, action: torch.Tensor, set: Hyperrectangle
    ) -> LinearFF:
        if not isinstance(belief, LinearFF):
            raise TypeError(
                "NeuralActionLRFF.propagate_set_complement expects a LinearFF belief, got "
                f"{type(belief).__name__}"
            )
        full_prop = self.propagate(belief, action)
        set_prop = self.propagate_set(belief, action, set)
        cp = full_prop.c() - set_prop.c()
        return LinearFF(
            self.a,
            self.phi,
            FixedParameters(cp),
            full_prop.psi,
            numerical_tolerance=belief.numerical_tolerance,
            renormalize_h=False,
            register_modules=False,
        )

    def propagate_set_difference(
        self,
        belief: DensityModel,
        action: torch.Tensor,
        include: Hyperrectangle,
        exclude: Hyperrectangle,
    ) -> LinearFF:
        if not isinstance(belief, LinearFF):
            raise TypeError(
                "NeuralActionLRFF.propagate_set_difference expects a LinearFF belief, got "
                f"{type(belief).__name__}"
            )
        include_prop = self.propagate_set(belief, action, include)
        exclude_prop = self.propagate_set(belief, action, include.intersection(exclude))
        cp = include_prop.c() - exclude_prop.c()
        return LinearFF(
            self.a,
            self.phi,
            FixedParameters(cp),
            include_prop.psi,
            numerical_tolerance=belief.numerical_tolerance,
            renormalize_h=False,
            register_modules=False,
        )


