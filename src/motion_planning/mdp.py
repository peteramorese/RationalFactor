from __future__ import annotations

import torch

from rational_factor.models.density_model import DensityModel, MarkovTransitionModel
from rational_factor.models.parameters import (
    DenseMatrixParameters,
    FixedParameters,
    NeuralParameters,
    Parameters,
    RowStochasticDenseMatrixParameters,
)
from rational_factor.models.factor_forms import (
    BeliefConditionedRFF,
    LinearFF,
    LinearRFF,
    QuadraticFF,
    QuadraticRFF,
)
from rational_factor.models.basis_functions import Basis, BetaBasis, SeparableGaussianBasis, GaussianKernelBasis
from rational_factor.models.belief_encoders import BeliefEncoder, linear_ff_moments
from rational_factor.models.structured_matrices import DenseMatrix, as_matrix
from rational_factor.models.structured_vectors import as_vector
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
    if not any(isinstance(p, NeuralParameters) for p in basis.params()):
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


class _ShiftedNeuralParameters(NeuralParameters):
    """NeuralParameters that adds a context-supplied shift tensor to its output.

    Used by :class:`NeuralBeliefLRFF` when ``center_psi_on_belief_mean=True``
    so the network predicts basis offsets relative to the incoming belief mean
    ``E_b[x]`` rather than absolute world coordinates.
    """

    def __init__(self, *args, shift_key: str = "belief_mean", **kwargs):
        super().__init__(*args, **kwargs)
        self.shift_key = shift_key

    def __call__(self, **context) -> torch.Tensor:
        out = super().__call__(**context)
        shift = context.get(self.shift_key)
        if shift is not None:
            # out has shape (batch, features, n_basis); shift has shape (1, features).
            out = out + shift.unsqueeze(-1)
        return out


class NeuralBeliefLRFF(MarkovDecisionProcess, BeliefConditionedRFF):
    r"""Belief- and action-conditioned linear RFF with exact belief propagation.

    The input reference density ``g_in(x) = belief.a @ belief.phi(x)`` and
    input basis come *only* from the supplied LinearFF belief. The trainable
    network conditions the output basis ``psi(y; context)`` (shared as
    ``phi = psi`` for ``g_out(y) = a(context) @ psi(y; context)``), its
    independent coefficients ``a(context)``, and row-stochastic ``B(context)``
    on ``context = [encode(belief), action]``. BeliefConditionedRFF constructs
    a nonnegative, exactly normalized conditional transition from these.

    Sharing ``phi = psi`` ties the next step's conditioner basis directly to the
    output basis trained by the conditional likelihood, while keeping ``a``
    independently conditioned on the belief encoding and action. When
    ``center_psi_on_belief_mean=True`` (the default), the output basis means
    are parameterized residually as ``E_belief[x] + delta(context)`` so ``psi``
    stays centered on translating beliefs.

    A single action applies to the whole belief during propagation (including
    restricted propagation). For conditional log likelihood, different rows
    may use different actions while sharing the same belief and encoding.
    The output basis is separable Gaussian so rectangle overlaps remain
    analytically computable. Parameter batches and belief encoders are currently
    singleton; per-row control batching is supported in log_density only.
    """

    def __init__(
        self,
        features: int,
        action_features: int,
        encoder: BeliefEncoder,
        n_g_basis: int,
        n_psi_basis: int | None = None,
        *,
        hidden_features: int = 128,
        num_hidden_layers: int = 2,
        activation=torch.nn.Tanh,
        zero_init_last: bool = False,
        min_std: float = 1e-3,
        numerical_tolerance: float = 1e-20,
        center_psi_on_belief_mean: bool = True,
    ):
        if not isinstance(encoder, BeliefEncoder):
            raise TypeError("encoder must be a BeliefEncoder")
        if getattr(encoder, "dim", None) != features:
            raise ValueError("encoder dimension must match features")
        encoding_dim = getattr(encoder, "encoding_dim", None)
        if not isinstance(encoding_dim, int) or encoding_dim <= 0:
            raise ValueError("encoder must provide a positive encoding_dim")
        if n_psi_basis is None:
            n_psi_basis = n_g_basis
        if features <= 0 or action_features <= 0 or n_g_basis <= 0 or n_psi_basis <= 0:
            raise ValueError("features, action_features, and basis sizes must be positive")
        if n_psi_basis != n_g_basis:
            raise ValueError(
                "NeuralBeliefLRFF shares the output phi and psi bases, "
                f"so n_g_basis ({n_g_basis}) must equal n_psi_basis ({n_psi_basis})"
            )
        if min_std <= 0:
            raise ValueError("min_std must be positive")

        context_features = encoding_dim + action_features
        context_key = "belief_action"
        shift_key = "belief_mean"

        def neural(out_shape, *, positive=False, epsilon=0.0, shifted=False):
            cls = _ShiftedNeuralParameters if shifted else NeuralParameters
            extra = {"shift_key": shift_key} if shifted else {}
            return cls(
                in_features=context_features,
                out_features=out_shape,
                batch_shape=(1,),
                context_key=context_key,
                hidden_features=hidden_features,
                num_hidden_layers=num_hidden_layers,
                activation=activation,
                zero_init_last=zero_init_last,
                positive=positive,
                epsilon=epsilon,
                **extra,
            )

        a = neural((n_g_basis,), positive=True)
        psi = SeparableGaussianBasis(
            neural((features, n_psi_basis), shifted=bool(center_psi_on_belief_mean)),
            neural((features, n_psi_basis), positive=True, epsilon=min_std),
        )
        phi = psi
        B = RowStochasticDenseMatrixParameters(neural((n_g_basis, n_psi_basis)))
        BeliefConditionedRFF.__init__(
            self, a, phi, psi, B, numerical_tolerance=numerical_tolerance
        )
        self.encoder = encoder
        self.action_features = action_features
        self.encoding_dim = encoding_dim
        self.n_g_basis = n_g_basis
        self.n_psi_basis = n_psi_basis
        self.center_psi_on_belief_mean = bool(center_psi_on_belief_mean)
        self._context_key = context_key
        self._shift_key = shift_key

    def _condition(self, belief: DensityModel, action: torch.Tensor,
                   n_data: int | None = None) -> dict[str, torch.Tensor]:
        if not isinstance(belief, LinearFF):
            raise TypeError(f"NeuralBeliefLRFF requires a LinearFF belief, got {type(belief).__name__}")
        if belief.features != self.features:
            raise ValueError("belief and transition dimensions must match")
        dtype, device = self.dtype_device()
        action = torch.as_tensor(action, dtype=dtype, device=device)
        if action.shape == (self.action_features,):
            action = action.unsqueeze(0)
        if action.ndim != 2 or action.shape[1] != self.action_features:
            raise ValueError(
                f"action must have shape ({self.action_features},), "
                f"(1, {self.action_features}), or (n_data, {self.action_features}) "
                f"for log_density; got {tuple(action.shape)}"
            )
        if n_data is None and action.shape[0] != 1:
            raise ValueError("propagation requires one action shared by the entire belief")
        if n_data is not None and action.shape[0] not in (1, n_data):
            raise ValueError("action batch must be 1 or match the number of transition pairs")

        # Compute the belief embedding once, irrespective of how many (x,u,y)
        # observations are evaluated. Do not detach: both parameter networks and
        # the encoder must remain differentiable.
        embedding = self.encoder.encode(belief)
        if embedding.shape != (1, self.encoding_dim):
            raise ValueError(
                f"encoder must return shape (1, {self.encoding_dim}), got {tuple(embedding.shape)}"
            )
        embedding = embedding.to(dtype=dtype, device=device)
        context = torch.cat((embedding.expand(action.shape[0], -1), action), dim=-1)
        out = {self._context_key: context}
        if self.center_psi_on_belief_mean:
            mean, _ = linear_ff_moments(belief)
            out[self._shift_key] = mean.to(dtype=dtype, device=device)
        return out

    def log_density(self, xp: torch.Tensor, *, conditioner: torch.Tensor,
                    action: torch.Tensor, belief: LinearFF):
        if (xp.ndim != 2 or conditioner.ndim != 2
                or xp.shape != conditioner.shape or xp.shape[1] != self.features):
            raise ValueError("xp and conditioner must have matching shape (n_data, features)")
        context = self._condition(belief, action, n_data=xp.shape[0])
        return BeliefConditionedRFF.log_density(
            self, xp, conditioner=conditioner, belief=belief, **context
        )

    def forward(self, xp: torch.Tensor, *, conditioner: torch.Tensor,
                action: torch.Tensor, belief: LinearFF):
        return self.log_density(xp, conditioner=conditioner, action=action,
                                belief=belief).exp()

    def _output_at_context(self, belief: LinearFF, cp: torch.Tensor,
                           context: dict[str, torch.Tensor]) -> LinearFF:
        # The output belief must be independent of any future action/encoding
        # arguments. Store the *evaluated* tensors, not the neural providers.
        # FixedParameters does not detach, preserving multi-step gradients.
        output_basis = _basis_at_context(self.psi, **context)
        return LinearFF(
            FixedParameters(self.a(**context)),
            output_basis,
            FixedParameters(cp),
            output_basis,
            numerical_tolerance=belief.numerical_tolerance,
            renormalize_h=False,
            register_modules=False,
        )

    @staticmethod
    def _sum_boxes(cp: torch.Tensor, region: Hyperrectangle) -> torch.Tensor:
        if region.is_batched:
            return cp.sum(dim=0, keepdim=True)
        return cp

    def propagate(self, belief: DensityModel, action: torch.Tensor) -> LinearFF:
        context = self._condition(belief, action)
        cp = self._propagate_conditioned(belief, **context)
        return self._output_at_context(belief, cp, context)

    def propagate_set(self, belief: DensityModel, action: torch.Tensor,
                      set: Hyperrectangle) -> LinearFF:
        context = self._condition(belief, action)
        cp = self._propagate_conditioned(belief, domain=set, **context)
        return self._output_at_context(belief, self._sum_boxes(cp, set), context)

    def propagate_set_complement(self, belief: DensityModel, action: torch.Tensor,
                                 set: Hyperrectangle) -> LinearFF:
        context = self._condition(belief, action)
        full = self._propagate_conditioned(belief, **context)
        restricted = self._sum_boxes(
            self._propagate_conditioned(belief, domain=set, **context), set
        )
        return self._output_at_context(belief, full - restricted, context)

    def propagate_set_difference(self, belief: DensityModel, action: torch.Tensor,
                                 include: Hyperrectangle,
                                 exclude: Hyperrectangle) -> LinearFF:
        context = self._condition(belief, action)
        included = self._sum_boxes(
            self._propagate_conditioned(belief, domain=include, **context), include
        )
        intersection = include.intersection(exclude)
        excluded = self._sum_boxes(
            self._propagate_conditioned(belief, domain=intersection, **context),
            intersection,
        )
        return self._output_at_context(belief, included - excluded, context)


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
