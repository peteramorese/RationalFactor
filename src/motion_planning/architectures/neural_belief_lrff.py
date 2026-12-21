"""Moment-encoded belief-conditioned linear RFF."""

from __future__ import annotations

import torch

from rational_factor.models.basis_functions import SeparableGaussianBasis
from rational_factor.models.belief_encoders import BeliefEncoder, linear_ff_moments
from rational_factor.models.density_model import DensityModel
from rational_factor.models.factor_forms import BeliefConditionedRFF, LinearFF
from rational_factor.models.parameters import FixedParameters, NeuralMultiParameters, RowStochasticDenseMatrixParameters
from rational_factor.tools.set import Hyperrectangle

from .common import MarkovDecisionProcess, _basis_at_context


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

        parameter_net = NeuralMultiParameters(
            in_features=context_features,
            heads={
                "a": {"shape": (n_g_basis,), "positive": True},
                "psi_mean": {
                    "shape": (features, n_psi_basis),
                    "shift_key": shift_key if center_psi_on_belief_mean else None,
                },
                "psi_std": {
                    "shape": (features, n_psi_basis),
                    "positive": True,
                    "epsilon": min_std,
                },
                "B": {"shape": (n_g_basis, n_psi_basis)},
            },
            batch_shape=(1,),
            context_key=context_key,
            hidden_features=hidden_features,
            num_hidden_layers=num_hidden_layers,
            activation=activation,
            zero_init_last=zero_init_last,
        )

        a = parameter_net.head("a")
        psi = SeparableGaussianBasis(
            parameter_net.head("psi_mean"),
            parameter_net.head("psi_std"),
        )
        phi = psi
        B = RowStochasticDenseMatrixParameters(parameter_net.head("B"))
        BeliefConditionedRFF.__init__(
            self, a, phi, psi, B, numerical_tolerance=numerical_tolerance
        )
        self.parameter_net = parameter_net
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
        out[self.parameter_net.cache_key] = self.parameter_net.eval_flat(**out)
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


