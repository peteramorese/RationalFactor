"""Differentiable, basis-order-invariant feature encoders for LinearFF beliefs.

All encoders return a tensor of shape (1, encoding_dim) for a singleton
LinearFF belief.  Gaussian feature bases use full trainable covariance matrices;
they can take inner products against full or separable Gaussian belief bases.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Sequence

import torch

from .basis_functions import Basis, BSpline1DBasis, GaussianBasis, SeparableGaussianBasis
from .density_model import DensityModel
from .factor_forms import LinearFF
from .mlp import MLP
from .parameters import FixedParameters, PSDMatrixParameters, TrainableParameters


class BeliefEncoder(torch.nn.Module, ABC):
    """Abstract interface for mapping a density to a fixed-length encoding."""

    @abstractmethod
    def encode(self, belief: DensityModel) -> torch.Tensor:
        """Encode ``belief`` as a row vector of learned features."""

    def forward(self, belief: DensityModel) -> torch.Tensor:
        return self.encode(belief)


class LinearFFEncoder(BeliefEncoder):
    """Common LinearFF validation, optional belief normalization, and MLP construction."""

    def __init__(
        self,
        dim: int,
        in_features: int,
        encoding_dim: int,
        hidden_features: int = 128,
        num_hidden_layers: int = 2,
        *,
        normalize_belief: bool = True,
    ):
        super().__init__()
        if dim < 1 or in_features < 1 or encoding_dim < 1:
            raise ValueError("dim, in_features and encoding_dim must be positive")
        self.dim = int(dim)
        self.encoding_dim = int(encoding_dim)
        self.normalize_belief = bool(normalize_belief)
        self.network = MLP(
            in_features=in_features,
            out_features=encoding_dim,
            hidden_features=hidden_features,
            num_hidden_layers=num_hidden_layers,
            zero_init_last=False,  # allow gradients to reach the input locations immediately
        )

    @staticmethod
    def normalize(belief: LinearFF) -> LinearFF:
        """Return a unit-mass ``LinearFF`` with its normalization constant absorbed into ``c``."""
        if not isinstance(belief, LinearFF):
            raise TypeError(f"expected a LinearFF belief, got {type(belief).__name__}")
        return belief.absorb_norm_constant()

    def _validate_belief(self, belief: DensityModel) -> LinearFF:
        if not isinstance(belief, LinearFF):
            raise TypeError(f"expected a LinearFF belief, got {type(belief).__name__}")
        if belief.features != self.dim:
            raise ValueError(f"belief dimension {belief.features} != encoder dimension {self.dim}")
        if belief.phi.batch_size() != 1 or belief.psi.batch_size() != 1:
            raise ValueError("encoders currently require a singleton LinearFF parameter batch")
        return belief

    def _check_belief(self, belief: DensityModel) -> LinearFF:
        belief = self._validate_belief(belief)
        if self.normalize_belief:
            belief = self.normalize(belief)
        return belief

    @staticmethod
    def _coefficients(provider) -> torch.Tensor:
        values = provider()
        if hasattr(values, "to_dense"):
            values = values.to_dense()
        return values.reshape(1, -1)


class BeliefTokenizer(torch.nn.Module):
    """Independently embed the raw parameters of each basis function.

    ``basis_axis`` identifies the basis index in every parameter tensor;
    axis 0 is the batch axis. A LinearFF input is tokenized using phi only.
    Coefficients and belief normalization are never used.
    """

    def __init__(
        self,
        basis_param_dim: int,
        embedding_dim: int = 128,
        *,
        basis_axis: int = -1,
        hidden_features: int = 128,
        num_hidden_layers: int = 2,
    ):
        super().__init__()
        if basis_param_dim < 1 or embedding_dim < 1:
            raise ValueError("basis_param_dim and embedding_dim must be positive")
        self.basis_param_dim = basis_param_dim
        self.basis_axis = basis_axis
        self.embedding_dim = embedding_dim
        self.embedding = MLP(
            in_features=basis_param_dim,
            out_features=embedding_dim,
            hidden_features=hidden_features,
            num_hidden_layers=num_hidden_layers,
            zero_init_last=False,
        )

    def basis_parameters(self, basis: Basis) -> torch.Tensor:
        """Return raw parameter tokens of shape (batch, n_basis, basis_param_dim)."""
        batch, n = basis.batch_size(), basis.n_basis_functions()
        if n < 1:
            raise ValueError("basis must contain at least one function")
        tokens = []
        for provider in basis.params():
            value = provider()
            if hasattr(value, "to_dense"):
                value = value.to_dense()
            if not -value.ndim < self.basis_axis < value.ndim or self.basis_axis == 0:
                raise ValueError("basis_axis must identify a non-batch parameter axis")
            if value.shape[0] != batch or value.shape[self.basis_axis] != n:
                raise ValueError("parameter shape does not match batch size and basis count")
            tokens.append(value.movedim(self.basis_axis, 1).reshape(batch, n, -1))
        if not tokens:
            raise ValueError("basis.params() must provide per-basis parameters")
        params = torch.cat(tokens, dim=-1)
        if params.shape[-1] != self.basis_param_dim:
            raise ValueError(f"expected {self.basis_param_dim} parameters per basis, got {params.shape[-1]}")
        return params

    def basis_embeddings(self, basis: Basis) -> torch.Tensor:
        """Return independent embeddings, before self-attention."""
        params = self.basis_parameters(basis)
        return self.embedding(params.flatten(0, 1)).reshape(
            *params.shape[:2], self.embedding_dim,
        )

    def forward(self, basis: Basis | LinearFF) -> torch.Tensor:
        """Return independent tokens of shape (batch, n_basis, embedding_dim)."""
        return self.basis_embeddings(basis.phi if isinstance(basis, LinearFF) else basis)


class BasisAttentionEncoder(LinearFFEncoder):
    """Aggregate shared basis tokens into a permutation-invariant belief encoding."""

    def __init__(
        self,
        dim: int,
        encoding_dim: int,
        tokenizer: BeliefTokenizer,
        *,
        num_heads: int = 4,
        hidden_features: int = 128,
        num_hidden_layers: int = 2,
    ):
        embedding_dim = tokenizer.embedding_dim
        if num_heads < 1 or embedding_dim % num_heads != 0:
            raise ValueError("embedding_dim must be divisible by a positive num_heads")
        super().__init__(
            dim, embedding_dim, encoding_dim, hidden_features, num_hidden_layers,
            normalize_belief=False,
        )
        self.tokenizer = tokenizer
        self.attention = torch.nn.MultiheadAttention(
            embedding_dim, num_heads, batch_first=True,
        )

    def _pool_tokens(self, e: torch.Tensor) -> torch.Tensor:
        attended, _ = self.attention(e, e, e, need_weights=False)
        return (e + attended).mean(dim=1)

    def encode_tokens(self, e: torch.Tensor) -> torch.Tensor:
        """Encode precomputed tokens without running the tokenizer again."""
        return self.network(self._pool_tokens(e))

    def features(self, belief: DensityModel) -> torch.Tensor:
        belief = self._validate_belief(belief)
        return self._pool_tokens(self.tokenizer(belief.phi))

    def encode(self, belief: DensityModel) -> torch.Tensor:
        return self.network(self.features(belief))


class GaussianFFEncoder(LinearFFEncoder):
    """Base encoder for Gaussian LinearFF beliefs with optional basis-std clamping."""

    _GAUSSIAN_BASES = (GaussianBasis, SeparableGaussianBasis)

    def __init__(
        self,
        dim: int,
        in_features: int,
        encoding_dim: int,
        hidden_features: int = 128,
        num_hidden_layers: int = 2,
        *,
        min_std: float | Sequence[float] | torch.Tensor | None = None,
        normalize_belief: bool = True,
    ):
        super().__init__(
            dim,
            in_features,
            encoding_dim,
            hidden_features,
            num_hidden_layers,
            normalize_belief=normalize_belief,
        )
        if min_std is not None:
            self.register_buffer("_min_std", self._normalize_min_std(min_std, self.dim), persistent=False)
        else:
            self._min_std = None

    @staticmethod
    def _normalize_min_std(
        min_std: float | Sequence[float] | torch.Tensor,
        dim: int,
        *,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> torch.Tensor:
        """Validate and broadcast ``min_std`` to shape ``(dim,)``."""
        tensor = torch.as_tensor(min_std, dtype=dtype, device=device)
        if not tensor.is_floating_point():
            tensor = tensor.to(dtype=torch.get_default_dtype() if dtype is None else dtype)
        if tensor.ndim == 0:
            tensor = tensor.expand(dim).clone()
        elif tensor.ndim == 1 and tensor.shape[0] == dim:
            tensor = tensor.clone()
        else:
            raise ValueError(
                f"min_std must be a scalar or 1D sequence of length {dim}, got shape {tuple(tensor.shape)}"
            )
        if not bool(torch.isfinite(tensor).all()) or bool((tensor < 0).any()):
            raise ValueError("min_std entries must be finite and nonnegative")
        return tensor

    @staticmethod
    def _clamp_gaussian_basis_std(
        basis: GaussianBasis | SeparableGaussianBasis,
        min_std: torch.Tensor,
    ) -> GaussianBasis | SeparableGaussianBasis:
        if isinstance(basis, SeparableGaussianBasis):
            mu, std = basis.means_stds()
            floor = min_std.to(device=std.device, dtype=std.dtype).view(1, -1, 1)
            clamped_std = torch.maximum(std, floor)
            return SeparableGaussianBasis(
                FixedParameters(mu),
                FixedParameters(clamped_std),
                coeffs=basis.coeffs,
            )

        mu, cov = basis.means_covariances()
        floor = min_std.to(device=cov.device, dtype=cov.dtype)
        active = floor > 0
        if not bool(active.any()):
            return basis
        if bool(active.all()):
            inv_floor = floor.reciprocal()
            scaled = cov * inv_floor[:, None] * inv_floor[None, :]
            scaled = 0.5 * (scaled + scaled.transpose(-1, -2))
            evals, evecs = torch.linalg.eigh(scaled)
            clamped_scaled = (evecs * evals.clamp_min(1.0).unsqueeze(-2)) @ evecs.transpose(-1, -2)
            clamped_cov = clamped_scaled * floor[:, None] * floor[None, :]
            clamped_cov = 0.5 * (clamped_cov + clamped_cov.transpose(-1, -2))
        else:
            idx = active.nonzero(as_tuple=False).squeeze(-1)
            sub_floor = floor[idx]
            inv_floor = sub_floor.reciprocal()
            sub = cov.index_select(-2, idx).index_select(-1, idx)
            scaled = sub * inv_floor[:, None] * inv_floor[None, :]
            scaled = 0.5 * (scaled + scaled.transpose(-1, -2))
            evals, evecs = torch.linalg.eigh(scaled)
            clamped_scaled = (evecs * evals.clamp_min(1.0).unsqueeze(-2)) @ evecs.transpose(-1, -2)
            clamped_sub = clamped_scaled * sub_floor[:, None] * sub_floor[None, :]
            delta_sub = clamped_sub - sub
            delta = torch.zeros_like(cov)
            delta[..., idx.unsqueeze(-1), idx.unsqueeze(0)] = delta_sub
            clamped_cov = 0.5 * ((cov + delta) + (cov + delta).transpose(-1, -2))
        return GaussianBasis(
            FixedParameters(mu),
            FixedParameters(clamped_cov),
            coeffs=basis.coeffs,
        )

    @classmethod
    def clamp_belief(
        cls,
        belief: LinearFF,
        min_std: float | Sequence[float] | torch.Tensor,
    ) -> LinearFF:
        """Return a Gaussian ``LinearFF`` whose basis standard deviations are at least ``min_std``.

        ``min_std`` may be a nonnegative scalar or a per-axis sequence/tensor of length
        ``belief.features``. For ``SeparableGaussianBasis`` each component's standard
        deviation along axis ``i`` is clamped to ``max(std_i, min_std_i)``. For full
        ``GaussianBasis`` covariances, the minimum variance along each active axis is
        enforced via an SPD-preserving Loewner update. The returned ``LinearFF`` is
        auto-normalized so widening basis components preserves unit total mass.
        """
        if not isinstance(belief, LinearFF):
            raise TypeError(f"expected a LinearFF belief, got {type(belief).__name__}")
        if not isinstance(belief.phi, cls._GAUSSIAN_BASES) or not isinstance(belief.psi, cls._GAUSSIAN_BASES):
            raise TypeError("GaussianFFEncoder requires Gaussian or SeparableGaussian belief bases")
        dtype, device = belief.dtype_device()
        floor = cls._normalize_min_std(min_std, belief.features, dtype=dtype, device=device)
        if not bool((floor > 0).any()):
            return belief
        phi_clamped = cls._clamp_gaussian_basis_std(belief.phi, floor)
        psi_clamped = (
            phi_clamped
            if belief.phi is belief.psi
            else cls._clamp_gaussian_basis_std(belief.psi, floor)
        )
        return LinearFF(
            FixedParameters(belief.a()),
            phi_clamped,
            FixedParameters(belief.c()),
            psi_clamped,
            numerical_tolerance=belief.numerical_tolerance,
            renormalize_h=True,
            register_modules=False,
        )

    def _check_belief(self, belief: DensityModel) -> LinearFF:
        belief = self._validate_belief(belief)
        if not isinstance(belief.phi, self._GAUSSIAN_BASES) or not isinstance(belief.psi, self._GAUSSIAN_BASES):
            raise TypeError("GaussianFFEncoder requires Gaussian or SeparableGaussian belief bases")
        if self._min_std is not None:
            belief = self.clamp_belief(belief, self._min_std)
        if self.normalize_belief:
            belief = self.normalize(belief)
        return belief


class ClampedBeliefEncoder(BeliefEncoder):
    """Wrap any ``BeliefEncoder`` to clamp incoming Gaussian ``LinearFF`` basis stds before encoding."""

    def __init__(
        self,
        encoder: BeliefEncoder,
        min_std: float | Sequence[float] | torch.Tensor,
        *,
        dim: int | None = None,
    ):
        super().__init__()
        if not isinstance(encoder, BeliefEncoder):
            raise TypeError(f"expected a BeliefEncoder, got {type(encoder).__name__}")
        self.encoder = encoder
        resolved_dim = getattr(encoder, "dim", None) if dim is None else int(dim)
        if resolved_dim is not None:
            floor = GaussianFFEncoder._normalize_min_std(min_std, resolved_dim)
            self.register_buffer("_min_std", floor, persistent=False)
            self._raw_min_std = None
        else:
            self._min_std = None
            self._raw_min_std = min_std

    def _prepare(self, belief: DensityModel) -> DensityModel:
        floor = self._min_std if self._min_std is not None else self._raw_min_std
        return GaussianFFEncoder.clamp_belief(belief, floor)

    def features(self, belief: DensityModel) -> torch.Tensor:
        if not hasattr(self.encoder, "features"):
            raise AttributeError(f"{type(self.encoder).__name__} does not define features()")
        return self.encoder.features(self._prepare(belief))

    def encode(self, belief: DensityModel) -> torch.Tensor:
        return self.encoder.encode(self._prepare(belief))


class _GaussianFeatureEncoder(GaussianFFEncoder):
    """Shared construction/registration for a trainable full Gaussian xi basis."""

    def __init__(
        self,
        dim: int,
        n_basis: int,
        encoding_dim: int,
        in_features: int,
        *,
        xi: GaussianBasis | None = None,
        feature_std: float = 1.0,
        hidden_features: int = 128,
        num_hidden_layers: int = 2,
        min_std: float | Sequence[float] | torch.Tensor | None = None,
        normalize_belief: bool = True,
    ):
        super().__init__(
            dim,
            in_features,
            encoding_dim,
            hidden_features,
            num_hidden_layers,
            min_std=min_std,
            normalize_belief=normalize_belief,
        )
        if n_basis < 1:
            raise ValueError("n_basis must be positive")
        if xi is None:
            if feature_std <= 0:
                raise ValueError("feature_std must be positive")
            means = torch.randn(1, n_basis, dim)
            factor = (feature_std * torch.eye(dim)).expand(1, n_basis, dim, dim).clone()
            xi = GaussianBasis(
                TrainableParameters(trainable_init_values=means),
                PSDMatrixParameters(TrainableParameters(trainable_init_values=factor)),
            )
        if not isinstance(xi, GaussianBasis):
            raise TypeError("xi must be a full GaussianBasis")
        if xi.dim() != dim or xi.n_basis_functions() != n_basis or xi.batch_size() != 1:
            raise ValueError("xi must have dimension dim and shape (1, n_basis, dim)")
        self.xi = xi
        # Basis is not an nn.Module: explicitly register its trainable parameter
        # providers and the default coefficient provider for .to()/state_dict().
        params, coeffs = Basis.get_deduplicated_module_list([xi])
        self._xi_modules = torch.nn.ModuleList(dict.fromkeys([*params, *coeffs]))


class InnerProductEncoder(_GaussianFeatureEncoder):
    r"""Encode the full belief via ``z_i = integral xi_i(x) p(x) dx``.

    ``Omega3(xi, belief.phi, belief.psi)`` is (1, p, n_g, n_h).
    The contraction is O(p*n_g*n_h) in the number of basis components,
    plus O(n_g*n_h) to normalize a LinearFF that has automatic normalization.
    """

    def __init__(
        self,
        dim: int,
        n_basis: int,
        encoding_dim: int,
        *,
        xi: GaussianBasis | None = None,
        feature_std: float = 1.0,
        hidden_features: int = 128,
        num_hidden_layers: int = 2,
        min_std: float | Sequence[float] | torch.Tensor | None = None,
        normalize_belief: bool = True,
    ):
        super().__init__(
            dim, n_basis, encoding_dim, n_basis, xi=xi,
            feature_std=feature_std, hidden_features=hidden_features,
            num_hidden_layers=num_hidden_layers, min_std=min_std,
            normalize_belief=normalize_belief,
        )

    def features(self, belief: DensityModel) -> torch.Tensor:
        """Return the analytical (batch, p) feature matrix before the MLP."""
        belief = self._check_belief(belief)
        omega3 = self.xi.Omega3(belief.phi, belief.psi)
        a = self._coefficients(belief.a)
        c = self._coefficients(belief.c)
        features = torch.einsum("bpij,bi,bj->bp", omega3, a, c)
        if belief.is_auto_normalized():
            features = features * belief.norm_constant().reshape(-1, 1)
        return features

    def encode(self, belief: DensityModel) -> torch.Tensor:
        return self.network(self.features(belief))


class FactorFormInnerProductEncoder(_GaussianFeatureEncoder):
    r"""Separately encode g and h, then combine them symmetrically.

    The raw Omega2 contractions compute <xi_i,g> and <xi_i,h>.
    Each factor is divided by its own integral to eliminate the arbitrary
    positive scale of a factorization.  ``[u + v, u * v]`` is unchanged when
    the two factors are interchanged, or when basis components are reordered.
    This path uses only Omega1 and Omega2: O(p*(n_g+n_h)), not Omega3.
    The separate features do *not* determine the full belief overlap exactly.
    """

    def __init__(
        self,
        dim: int,
        n_basis: int,
        encoding_dim: int,
        *,
        xi: GaussianBasis | None = None,
        feature_std: float = 1.0,
        hidden_features: int = 128,
        num_hidden_layers: int = 2,
        min_std: float | Sequence[float] | torch.Tensor | None = None,
        normalize_belief: bool = True,
    ):
        super().__init__(
            dim, n_basis, encoding_dim, 2 * n_basis, xi=xi,
            feature_std=feature_std, hidden_features=hidden_features,
            num_hidden_layers=num_hidden_layers, min_std=min_std,
            normalize_belief=normalize_belief,
        )

    @staticmethod
    def _factor_features(xi: GaussianBasis, basis: Basis, coefficients: torch.Tensor) -> torch.Tensor:
        omega2 = xi.Omega2(basis).to_dense()  # (1, p, n)
        overlap = torch.einsum("bpn,bn->bp", omega2, coefficients)
        omega1 = basis.Omega1()
        if hasattr(omega1, "to_dense"):
            omega1 = omega1.to_dense()
        integral = (omega1 * coefficients).sum(dim=-1, keepdim=True)
        # A nonzero nonnegative factor must have positive total mass.
        if bool((integral <= 0).any()):
            raise ValueError("both belief factors must have positive integrals")
        return overlap / integral

    def features(self, belief: DensityModel) -> torch.Tensor:
        """Return symmetric (1, 2*p) factor features, without Omega3."""
        belief = self._check_belief(belief)
        g = self._factor_features(self.xi, belief.phi, self._coefficients(belief.a))
        h = self._factor_features(self.xi, belief.psi, self._coefficients(belief.c))
        return torch.cat((g + h, g * h), dim=-1)

    def encode(self, belief: DensityModel) -> torch.Tensor:
        return self.network(self.features(belief))


class EvaluationEncoder(GaussianFFEncoder):
    """Evaluate the LinearFF density at trainable points, then apply an MLP.

    Evaluating g and h at p points takes O(p*(n_g+n_h)) basis evaluations.
    When the belief uses automatic normalization, ``belief.log_density`` also
    computes its normalization overlap at O(n_g*n_h). For already-normalized
    LinearFF beliefs (renormalize_h=False), the cost is O(p*n).
    """

    def __init__(
        self,
        dim: int,
        n_points: int,
        encoding_dim: int,
        *,
        points: torch.Tensor | None = None,
        hidden_features: int = 128,
        num_hidden_layers: int = 2,
        min_std: float | Sequence[float] | torch.Tensor | None = None,
        normalize_belief: bool = True,
    ):
        super().__init__(
            dim,
            n_points,
            encoding_dim,
            hidden_features,
            num_hidden_layers,
            min_std=min_std,
            normalize_belief=normalize_belief,
        )
        if n_points < 1:
            raise ValueError("n_points must be positive")
        if points is None:
            points = torch.randn(n_points, dim)
        if points.shape != (n_points, dim):
            raise ValueError(f"points must have shape ({n_points}, {dim})")
        self.points = torch.nn.Parameter(points.detach().clone())

    def features(self, belief: DensityModel) -> torch.Tensor:
        """Return true density evaluations with shape (1, n_points)."""
        belief = self._check_belief(belief)
        return belief.log_density(self.points).exp().reshape(1, -1)

    def encode(self, belief: DensityModel) -> torch.Tensor:
        return self.network(self.features(belief))


class MomentEncoder(GaussianFFEncoder):
    """Encode a Gaussian LinearFF via its exact analytical mean and covariance.

    Computes the closed-form first and second moments ``(mean, cov)`` from
    ``MomentEncoder.moments(belief)``, extracts ``[mean / mean_scale,
    upper_tri(cov) / cov_scale]``, and maps them through an MLP. Unlike fixed
    evaluation or inner-product probe points, moment features remain well-scaled
    and informative anywhere in state space as the belief translates.
    """

    @staticmethod
    def moments(belief: DensityModel) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute the exact analytical mean ``(1, d)`` and covariance ``(1, d, d)`` of a Gaussian LinearFF.

        Since each pairwise product ``phi_i(x) * psi_j(x)`` of Gaussian basis
        components is an unnormalized Gaussian with total mass ``Omega2_{ij}``,
        a singleton ``LinearFF`` is a finite Gaussian mixture with weights
        ``w_{ij} proportional to a_i * c_j * Omega2_{ij}``. This holds regardless of
        whether ``belief`` is auto-normalized or sub-normalized (returning the
        conditional moments of the normalized density).
        """
        if not isinstance(belief, LinearFF):
            raise TypeError(f"expected a LinearFF belief, got {type(belief).__name__}")
        if belief.phi.batch_size() != 1 or belief.psi.batch_size() != 1:
            raise ValueError("linear_ff_moments requires a singleton LinearFF parameter batch")
        if not isinstance(belief.phi, GaussianFFEncoder._GAUSSIAN_BASES) or not isinstance(
            belief.psi, GaussianFFEncoder._GAUSSIAN_BASES
        ):
            raise TypeError("linear_ff_moments requires Gaussian or SeparableGaussian belief bases")

        omega2 = belief.phi.Omega2(belief.psi).to_dense()  # (1, n_phi, n_psi)
        a = LinearFFEncoder._coefficients(belief.a)  # (1, n_phi)
        c = LinearFFEncoder._coefficients(belief.c)  # (1, n_psi)
        w = omega2 * a.unsqueeze(-1) * c.unsqueeze(-2)  # (1, n_phi, n_psi)
        eps = torch.finfo(w.dtype).tiny
        w = w / w.sum(dim=(-2, -1), keepdim=True).clamp_min(eps)

        if isinstance(belief.phi, SeparableGaussianBasis) and isinstance(belief.psi, SeparableGaussianBasis):
            mu1, s1 = belief.phi.means_stds()  # (1, d, n_phi)
            mu2, s2 = belief.psi.means_stds()  # (1, d, n_psi)
            v1 = s1.square().unsqueeze(-1)  # (1, d, n_phi, 1)
            v2 = s2.square().unsqueeze(-2)  # (1, d, 1, n_psi)
            v_sum = (v1 + v2).clamp_min(eps)
            v_prod = (v1 * v2) / v_sum  # (1, d, n_phi, n_psi)
            mu_prod = (mu1.unsqueeze(-1) * v2 + mu2.unsqueeze(-2) * v1) / v_sum
            mean = (w.unsqueeze(1) * mu_prod).sum(dim=(-2, -1))  # (1, d)
            diff = mu_prod - mean.unsqueeze(-1).unsqueeze(-1)  # (1, d, n_phi, n_psi)
            cov = torch.einsum("bij,bdij,beij->bde", w, diff, diff)
            cov = cov + torch.diag_embed((w.unsqueeze(1) * v_prod).sum(dim=(-2, -1)))
            return mean, cov

        # General path supporting full-covariance GaussianBasis (or mixed full/separable).
        mu1, cov1, _ = GaussianBasis._extract(belief.phi)  # (1, n_phi, d), (1, n_phi, d, d)
        mu2, cov2, _ = GaussianBasis._extract(belief.psi)  # (1, n_psi, d), (1, n_psi, d, d)
        prec1 = torch.linalg.inv(cov1)  # (1, n_phi, d, d)
        prec2 = torch.linalg.inv(cov2)  # (1, n_psi, d, d)
        prec_sum = prec1.unsqueeze(2) + prec2.unsqueeze(1)  # (1, n_phi, n_psi, d, d)
        cov_prod = torch.linalg.inv(prec_sum)  # (1, n_phi, n_psi, d, d)
        rhs1 = torch.einsum("bide,bie->bid", prec1, mu1).unsqueeze(2)
        rhs2 = torch.einsum("bjde,bje->bjd", prec2, mu2).unsqueeze(1)
        mu_prod = torch.einsum("bijde,bije->bijd", cov_prod, rhs1 + rhs2)  # (1, n_phi, n_psi, d)
        mean = torch.einsum("bij,bijd->bd", w, mu_prod)  # (1, d)
        diff = mu_prod - mean[:, None, None, :]  # (1, n_phi, n_psi, d)
        cov = torch.einsum("bij,bijd,bije->bde", w, diff, diff) + torch.einsum("bij,bijde->bde", w, cov_prod)
        return mean, cov

    def __init__(
        self,
        dim: int,
        encoding_dim: int,
        *,
        mean_scale: float = 1.0,
        cov_scale: float = 1.0,
        hidden_features: int = 128,
        num_hidden_layers: int = 2,
        min_std: float | Sequence[float] | torch.Tensor | None = None,
        normalize_belief: bool = True,
    ):
        in_features = dim + dim * (dim + 1) // 2
        super().__init__(
            dim,
            in_features,
            encoding_dim,
            hidden_features,
            num_hidden_layers,
            min_std=min_std,
            normalize_belief=normalize_belief,
        )
        if mean_scale <= 0 or cov_scale <= 0:
            raise ValueError("mean_scale and cov_scale must be positive")
        self.mean_scale = float(mean_scale)
        self.cov_scale = float(cov_scale)
        tri = torch.triu_indices(self.dim, self.dim)
        self.register_buffer("_tri_row", tri[0], persistent=False)
        self.register_buffer("_tri_col", tri[1], persistent=False)

    def features(self, belief: DensityModel) -> torch.Tensor:
        """Return scaled ``[mean, upper_tri(cov)]`` with shape ``(1, d + d*(d+1)//2)``."""
        belief = self._check_belief(belief)
        mean, cov = self.moments(belief)
        cov_tri = cov[:, self._tri_row, self._tri_col]
        return torch.cat((mean / self.mean_scale, cov_tri / self.cov_scale), dim=-1)

    def encode(self, belief: DensityModel) -> torch.Tensor:
        return self.network(self.features(belief))


linear_ff_moments = MomentEncoder.moments


class RidgeSplineEncoder(GaussianFFEncoder):
    r"""Encode a Gaussian LinearFF via ridge spline expectations.

    Feature ``k`` is ``E_{x ~ p}[f_k(u_k · x + b_k)]``, where ``f_k`` is a degree-1
    (C^0) open B-spline on trainable knots with linear tails, ``u_k`` is a
    trainable unit direction, and ``b_k`` is a trainable offset. Expanding
    ``p ∝ g h`` yields a GMM; each component projects to a 1D Gaussian, so the
    ridge expectation is closed form.
    """

    def __init__(
        self,
        dim: int,
        n_features: int,
        encoding_dim: int,
        *,
        n_knots: int = 5,
        knot_span: float = 3.0,
        hidden_features: int = 128,
        num_hidden_layers: int = 2,
        min_std: float | Sequence[float] | torch.Tensor | None = None,
        normalize_belief: bool = True,
    ):
        super().__init__(
            dim,
            n_features,
            encoding_dim,
            hidden_features,
            num_hidden_layers,
            min_std=min_std,
            normalize_belief=normalize_belief,
        )
        if n_features < 1:
            raise ValueError("n_features must be positive")
        if n_knots < 2:
            raise ValueError("n_knots must be at least 2")
        if knot_span <= 0:
            raise ValueError("knot_span must be positive")
        self.n_features = int(n_features)
        self.n_knots = int(n_knots)
        self.directions = torch.nn.Parameter(torch.randn(n_features, dim))
        self.offsets = torch.nn.Parameter(torch.zeros(n_features))
        # Ordered knots via start + cumulative softplus gaps (independent per ridge).
        starts = torch.full((n_features,), -float(knot_span))
        gap0 = 2.0 * float(knot_span) / (n_knots - 1)
        self.knot_start = torch.nn.Parameter(starts)
        self.knot_gap_raw = torch.nn.Parameter(
            torch.full((n_features, n_knots - 1), math.log(math.expm1(gap0)))
        )
        self.spline_coeffs = torch.nn.Parameter(torch.randn(n_features, n_knots) * 0.1)

    def knots(self) -> torch.Tensor:
        """Ordered knots with shape ``(n_features, n_knots)``."""
        gaps = torch.nn.functional.softplus(self.knot_gap_raw) + 1e-4
        return self.knot_start[:, None] + torch.cumsum(
            torch.cat([torch.zeros_like(gaps[:, :1]), gaps], dim=-1), dim=-1
        )

    def unit_directions(self) -> torch.Tensor:
        return torch.nn.functional.normalize(self.directions, dim=-1, eps=1e-8)

    def _expand_gmm(self, belief: LinearFF) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Expand ``g*h`` into mixture weights, means, and covariances.

        Returns ``weights (n,)``, ``means (n, dim)``, ``covs (n, dim, dim)`` for the
        (possibly normalized) belief, flattening the ``n_g * n_h`` product components.
        """
        mg, Sg, ag = GaussianBasis._extract(belief.phi)
        mh, Sh, ah = GaussianBasis._extract(belief.psi)
        a = self._coefficients(belief.a) * ag  # (1, n_g)
        c = self._coefficients(belief.c) * ah  # (1, n_h)
        Pg = torch.cholesky_inverse(torch.linalg.cholesky(Sg))
        Ph = torch.cholesky_inverse(torch.linalg.cholesky(Sh))
        # Pairwise product precision / mean.
        P = Pg[:, :, None] + Ph[:, None, :]                        # (1, ng, nh, d, d)
        lin = (Pg @ mg[..., None]).squeeze(-1)[:, :, None] + (
            Ph @ mh[..., None]
        ).squeeze(-1)[:, None, :]                                  # (1, ng, nh, d)
        chol_P = torch.linalg.cholesky(P)
        mu = torch.cholesky_solve(lin[..., None], chol_P).squeeze(-1)
        cov = torch.cholesky_inverse(chol_P)
        # Overlap amplitude z_ij N(mu, cov) = amp_i amp_j φ_i ψ_j.
        chol_g, chol_h = torch.linalg.cholesky(Sg), torch.linalg.cholesky(Sh)
        logdet_g = 2 * torch.log(torch.diagonal(chol_g, dim1=-2, dim2=-1)).sum(-1)
        logdet_h = 2 * torch.log(torch.diagonal(chol_h, dim1=-2, dim2=-1)).sum(-1)
        logdet_P = 2 * torch.log(torch.diagonal(chol_P, dim1=-2, dim2=-1)).sum(-1)
        quad_g = (mg.unsqueeze(2) * (Pg @ mg[..., None]).squeeze(-1).unsqueeze(2)).sum(-1)
        quad_h = (mh.unsqueeze(1) * (Ph @ mh[..., None]).squeeze(-1).unsqueeze(1)).sum(-1)
        quad_star = (lin * mu).sum(-1)
        d = self.dim
        log_z = -0.5 * (
            d * math.log(2 * math.pi) + logdet_g[:, :, None] + logdet_h[:, None, :]
            + logdet_P + quad_g + quad_h - quad_star
        )
        weights = (a[:, :, None] * c[:, None, :] * log_z.exp()).reshape(-1)
        if belief.is_auto_normalized():
            weights = weights * belief.norm_constant()
        return weights, mu.reshape(-1, d), cov.reshape(-1, d, d)

    @staticmethod
    def _linear_gaussian_integral(
        alpha: torch.Tensor,
        beta: torch.Tensor,
        lo: torch.Tensor,
        hi: torch.Tensor,
        mu: torch.Tensor,
        var: torch.Tensor,
        *,
        left_unbounded: bool = False,
        right_unbounded: bool = False,
    ) -> torch.Tensor:
        """``∫ (alpha + beta t) N(t; mu, var) dt`` on ``[lo, hi]`` (finite) or a one-sided tail."""
        sigma = var.clamp_min(1e-12).sqrt()
        sqrt2 = math.sqrt(2.0)
        inv_sqrt2pi = 1.0 / math.sqrt(2.0 * math.pi)

        def _cdf(z):
            return 0.5 * (1.0 + torch.erf(z / sqrt2))

        def _pdf(z):
            return inv_sqrt2pi * torch.exp(-0.5 * z.square())

        if left_unbounded:
            z = (hi - mu) / sigma
            mass, phi_hi, phi_lo = _cdf(z), _pdf(z), torch.zeros_like(z)
        elif right_unbounded:
            z = (lo - mu) / sigma
            mass, phi_lo, phi_hi = 1.0 - _cdf(z), _pdf(z), torch.zeros_like(z)
        else:
            z_lo, z_hi = (lo - mu) / sigma, (hi - mu) / sigma
            mass = _cdf(z_hi) - _cdf(z_lo)
            phi_lo, phi_hi = _pdf(z_lo), _pdf(z_hi)
        t_mom = mu * mass - sigma * (phi_hi - phi_lo)
        return alpha * mass + beta * t_mom

    def ridge_expectations(
        self,
        weights: torch.Tensor,
        means: torch.Tensor,
        covs: torch.Tensor,
    ) -> torch.Tensor:
        """Analytical ``∑_n w_n ∫ f_k(t) N(t; u_k·μ_n + b_k, u_k^T Σ_n u_k) dt``."""
        U = self.unit_directions()                          # (F, d)
        knots = self.knots()                                # (F, K)
        values = self.spline_coeffs                         # (F, K)
        mu = torch.einsum("fd,nd->fn", U, means) + self.offsets[:, None]
        var = torch.einsum("fd,nde,fe->fn", U, covs, U).clamp_min(1e-12)
        slopes = (values[:, 1:] - values[:, :-1]) / (knots[:, 1:] - knots[:, :-1])
        piece_alpha = values[:, :-1] - slopes * knots[:, :-1]
        F, N = mu.shape
        # Interior segments [ξ_k, ξ_{k+1}].
        n_int = self.n_knots - 1
        alpha_i = piece_alpha[:, None, :].expand(F, N, n_int)
        beta_i = slopes[:, None, :].expand(F, N, n_int)
        lo_i = knots[:, None, :-1].expand(F, N, n_int)
        hi_i = knots[:, None, 1:].expand(F, N, n_int)
        mu_e = mu.unsqueeze(-1).expand(F, N, n_int)
        var_e = var.unsqueeze(-1).expand(F, N, n_int)
        total = self._linear_gaussian_integral(alpha_i, beta_i, lo_i, hi_i, mu_e, var_e).sum(-1)
        # Linear tails: (-∞, ξ0] and [ξ_{K-1}, +∞) continuing the end slopes.
        a_l = piece_alpha[:, :1].expand(F, N)
        b_l = slopes[:, :1].expand(F, N)
        total = total + self._linear_gaussian_integral(
            a_l, b_l, knots[:, :1].expand(F, N), knots[:, :1].expand(F, N), mu, var,
            left_unbounded=True,
        )
        a_r = piece_alpha[:, -1:].expand(F, N)
        b_r = slopes[:, -1:].expand(F, N)
        total = total + self._linear_gaussian_integral(
            a_r, b_r, knots[:, -1:].expand(F, N), knots[:, -1:].expand(F, N), mu, var,
            right_unbounded=True,
        )
        return (total * weights).sum(dim=-1).unsqueeze(0)

    def eval_ridge(self, t: torch.Tensor, feature_index: int = 0) -> torch.Tensor:
        """Evaluate ridge spline ``f_k`` at 1D locations ``t`` (with linear tails)."""
        knots = self.knots()[feature_index]
        values = self.spline_coeffs[feature_index]
        open_knots = BSpline1DBasis.open_knots_from_breaks(knots, degree=1)
        interior = BSpline1DBasis.eval_basis(t, open_knots, 1, self.n_knots) @ values
        slope_l = (values[1] - values[0]) / (knots[1] - knots[0])
        slope_r = (values[-1] - values[-2]) / (knots[-1] - knots[-2])
        out = torch.where(t < knots[0], values[0] + slope_l * (t - knots[0]), interior)
        return torch.where(t > knots[-1], values[-1] + slope_r * (t - knots[-1]), out)

    def features(self, belief: DensityModel) -> torch.Tensor:
        """Return analytical ridge expectations with shape ``(1, n_features)``."""
        belief = self._check_belief(belief)
        weights, means, covs = self._expand_gmm(belief)
        return self.ridge_expectations(weights, means, covs)

    def encode(self, belief: DensityModel) -> torch.Tensor:
        return self.network(self.features(belief))
