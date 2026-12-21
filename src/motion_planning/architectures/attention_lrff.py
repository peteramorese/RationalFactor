"""Attention belief tokenizer RFF with a token-pair transition matrix.

``beta = encoder.encode_tokens(e)`` conditions each output basis head together
with its token. Each transition logit is ``S_ij = G(e_i, e_j, action)``; the
existing row-stochastic parameter template turns these logits into ``B``.
The incoming and outgoing reference bases have the same number of components,
so their indices can be paired. ``e`` always comes from the incoming belief.
"""

from __future__ import annotations

import torch

from .neural_belief_lrff import NeuralBeliefLRFF
from rational_factor.models.basis_functions import SeparableGaussianBasis
from rational_factor.models.belief_encoders import BasisAttentionEncoder, linear_ff_moments
from rational_factor.models.density_model import DensityModel
from rational_factor.models.factor_forms import BeliefConditionedRFF, LinearFF
from rational_factor.models.parameters import (
    NeuralMultiParameters,
    NeuralParameters,
    Parameters,
    RowStochasticDenseMatrixParameters,
)


class _TokenHead(Parameters):
    """Reorder a shared per-token head into the shapes expected by the RFF."""

    def __init__(self, head: Parameters, n_basis: int, features: int, *,
                 vector: bool = False, shift_key: str | None = None):
        shape = (n_basis,) if vector else (features, n_basis)
        super().__init__(shape=shape)
        self.head = head
        self.n_basis = n_basis
        self.features = features
        self.vector = vector
        self.shift_key = shift_key

    def __call__(self, **context: torch.Tensor) -> torch.Tensor:
        if not context:
            # RFF construction checks provider shapes before it has a belief.
            parent = self.head._parent
            dtype, device = parent.dtype_device()
            context = {parent.context_key: torch.zeros(
                1, self.n_basis, parent.in_features(), dtype=dtype, device=device
            )}
        values = self.head(**context)
        if self.vector:
            return values.squeeze(-1)
        values = values.transpose(-1, -2)
        if self.shift_key is not None and self.shift_key in context:
            values = values + context[self.shift_key].unsqueeze(-1)
        return values

    def is_trainable(self) -> bool:
        return True

    def is_module(self) -> bool:
        return False

    def dtype_device(self):
        return self.head.dtype_device()

    def parameter_modules(self) -> list[torch.nn.Module]:
        return self.head.parameter_modules()


class PairwiseScoreParameters(Parameters):
    """Unconstrained ``(batch, n, n)`` logits from shared token-pair MLP ``G``.

    The zero-context call supplies a shape-only placeholder for RFF setup.
    Actual evaluations require tokens and actions. The optional cached logits
    let an RFF use one score evaluation across its normalization and likelihood.
    """

    def __init__(
        self,
        n_basis: int,
        embedding_dim: int,
        action_features: int,
        *,
        hidden_features: int = 128,
        num_hidden_layers: int = 2,
        activation=torch.nn.Tanh,
    ):
        if min(n_basis, embedding_dim, action_features) <= 0:
            raise ValueError("basis count, embedding dimension and action dimension must be positive")
        super().__init__(shape=(n_basis, n_basis))
        self.n_basis = n_basis
        self.embedding_dim = embedding_dim
        self.action_features = action_features
        self.cache_key = f"_pair_scores_{id(self)}"
        self.network = NeuralParameters(
            in_features=2 * embedding_dim + action_features,
            out_features=1,
            context_key="pair_features",
            hidden_features=hidden_features,
            num_hidden_layers=num_hidden_layers,
            activation=activation,
            zero_init_last=False,
        )

    def __call__(self, **context: torch.Tensor) -> torch.Tensor:
        if self.cache_key in context:
            return context[self.cache_key]
        if not context:
            dtype, device = self.network.dtype_device()
            return torch.zeros(1, self.n_basis, self.n_basis, dtype=dtype, device=device)
        e, action = context["basis_tokens"], context["pair_action"]
        if e.ndim != 3 or e.shape[1:] != (self.n_basis, self.embedding_dim):
            raise ValueError(f"basis_tokens must have shape (batch, {self.n_basis}, {self.embedding_dim})")
        if action.ndim != 2 or action.shape != (e.shape[0], self.action_features):
            raise ValueError(f"pair_action must have shape ({e.shape[0]}, {self.action_features})")
        batch, n, _ = e.shape
        left = e[:, :, None, :].expand(batch, n, n, -1)
        right = e[:, None, :, :].expand(batch, n, n, -1)
        u = action[:, None, None, :].expand(batch, n, n, -1)
        pairs = torch.cat((left, right, u), dim=-1)
        return self.network(pair_features=pairs).squeeze(-1)

    def is_trainable(self) -> bool:
        return True

    def parameter_modules(self) -> list[torch.nn.Module]:
        return [self.network]


class AttentionBeliefLRFF(NeuralBeliefLRFF):
    """Belief-conditioned RFF with attention-pooled output basis and pairwise B.

    The tokenizer reads the incoming ``belief.phi``. Output ``phi = psi`` is a
    separable Gaussian basis with shared heads conditioned on
    ``[beta, token_j, action]``. ``B`` uses only individual incoming basis
    tokens and the action, then softmaxes each row.
    Inherited likelihood and propagation methods use the same RFF algebra as
    :class:`NeuralBeliefLRFF`.
    """

    def __init__(
        self,
        features: int,
        action_features: int,
        encoder: BasisAttentionEncoder,
        n_g_basis: int,
        n_psi_basis: int | None = None,
        *,
        hidden_features: int = 128,
        num_hidden_layers: int = 2,
        pair_hidden_features: int | None = None,
        pair_hidden_layers: int | None = None,
        activation=torch.nn.Tanh,
        zero_init_last: bool = False,
        min_std: float = 1e-3,
        numerical_tolerance: float = 1e-20,
        center_psi_on_belief_mean: bool = True,
    ):
        if not isinstance(encoder, BasisAttentionEncoder):
            raise TypeError("encoder must be a BasisAttentionEncoder")
        if encoder.dim != features:
            raise ValueError("encoder dimension must match features")
        if n_psi_basis is None:
            n_psi_basis = n_g_basis
        if min(features, action_features, n_g_basis, n_psi_basis) <= 0:
            raise ValueError("features, action features and basis sizes must be positive")
        if n_g_basis != n_psi_basis:
            raise ValueError("n_g_basis and n_psi_basis must match for token-pair B")
        if min_std <= 0:
            raise ValueError("min_std must be positive")

        context_key = "belief_action"
        shift_key = "belief_mean"
        parameter_net = NeuralMultiParameters(
            in_features=encoder.encoding_dim + encoder.tokenizer.embedding_dim + action_features,
            heads={
                "a": {"shape": (1,), "positive": True},
                "psi_mean": {"shape": (features,)},
                "psi_std": {
                    "shape": (features,),
                    "positive": True,
                    "epsilon": min_std,
                },
            },
            context_key=context_key,
            hidden_features=hidden_features,
            num_hidden_layers=num_hidden_layers,
            activation=activation,
            zero_init_last=zero_init_last,
        )
        pair_scores = PairwiseScoreParameters(
            n_g_basis, encoder.tokenizer.embedding_dim, action_features,
            hidden_features=pair_hidden_features or hidden_features,
            num_hidden_layers=num_hidden_layers if pair_hidden_layers is None else pair_hidden_layers,
            activation=activation,
        )
        a = _TokenHead(parameter_net.head("a"), n_g_basis, features, vector=True)
        mean = _TokenHead(
            parameter_net.head("psi_mean"), n_g_basis, features,
            shift_key=shift_key if center_psi_on_belief_mean else None,
        )
        std = _TokenHead(parameter_net.head("psi_std"), n_g_basis, features)
        psi = SeparableGaussianBasis(mean, std)
        B = RowStochasticDenseMatrixParameters(pair_scores)
        BeliefConditionedRFF.__init__(
            self, a, psi, psi, B,
            numerical_tolerance=numerical_tolerance,
        )
        self.parameter_net = parameter_net
        self.pair_scores = pair_scores
        self.encoder = encoder
        self.action_features = action_features
        self.encoding_dim = encoder.encoding_dim
        self.n_g_basis = n_g_basis
        self.n_psi_basis = n_psi_basis
        self.center_psi_on_belief_mean = bool(center_psi_on_belief_mean)
        self._context_key = context_key
        self._shift_key = shift_key

    def _condition(
        self, belief: DensityModel, action: torch.Tensor, n_data: int | None = None
    ) -> dict[str, torch.Tensor]:
        if not isinstance(belief, LinearFF):
            raise TypeError("AttentionBeliefLRFF requires a LinearFF belief")
        self.encoder._validate_belief(belief)
        if belief.phi.n_basis_functions() != self.n_g_basis:
            raise ValueError("incoming belief basis count must match n_g_basis")
        dtype, device = self.parameter_net.dtype_device()
        action = torch.as_tensor(action, dtype=dtype, device=device)
        if action.shape == (self.action_features,):
            action = action.unsqueeze(0)
        if action.ndim != 2 or action.shape[1] != self.action_features:
            raise ValueError("action must have shape (action_features,) or (batch, action_features)")
        if n_data is None and action.shape[0] != 1:
            raise ValueError("propagation requires a single action")
        if n_data is not None and action.shape[0] not in (1, n_data):
            raise ValueError("action batch must be 1 or match the transition batch")

        # Tokenize once. Both paths retain gradients to the tokenizer and belief.
        e = self.encoder.tokenizer(belief.phi).to(dtype=dtype, device=device)
        beta = self.encoder.encode_tokens(e)
        batch = action.shape[0]
        tokens = e.expand(batch, -1, -1)
        context = {
            self._context_key: torch.cat((
                beta[:, None, :].expand(batch, self.n_g_basis, -1),
                tokens,
                action[:, None, :].expand(batch, self.n_g_basis, -1),
            ), dim=-1),
            "basis_tokens": tokens,
            "pair_action": action,
        }
        if self.center_psi_on_belief_mean:
            mean, _ = linear_ff_moments(belief)
            context[self._shift_key] = mean.to(dtype=dtype, device=device)
        context[self.parameter_net.cache_key] = self.parameter_net.eval_flat(**context)
        context[self.pair_scores.cache_key] = self.pair_scores(**context)
        return context
