"""Differentiable, basis-order-invariant feature encoders for LinearFF beliefs.

All encoders return a tensor of shape (1, encoding_dim) for a singleton
LinearFF belief.  Gaussian feature bases use full trainable covariance matrices;
they can take inner products against full or separable Gaussian belief bases.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch

from .basis_functions import Basis, GaussianBasis, SeparableGaussianBasis
from .density_model import DensityModel
from .factor_forms import LinearFF
from .mlp import MLP
from .parameters import PSDMatrixParameters, TrainableParameters


class BeliefEncoder(torch.nn.Module, ABC):
    """Abstract interface for mapping a density to a fixed-length encoding."""

    @abstractmethod
    def encode(self, belief: DensityModel) -> torch.Tensor:
        """Encode ``belief`` as a row vector of learned features."""

    def forward(self, belief: DensityModel) -> torch.Tensor:
        return self.encode(belief)


class _LinearFFEncoder(BeliefEncoder):
    """Common LinearFF validation and MLP construction."""

    def __init__(
        self,
        dim: int,
        in_features: int,
        encoding_dim: int,
        hidden_features: int = 128,
        num_hidden_layers: int = 2,
    ):
        super().__init__()
        if dim < 1 or in_features < 1 or encoding_dim < 1:
            raise ValueError("dim, in_features and encoding_dim must be positive")
        self.dim = int(dim)
        self.encoding_dim = int(encoding_dim)
        self.network = MLP(
            in_features=in_features,
            out_features=encoding_dim,
            hidden_features=hidden_features,
            num_hidden_layers=num_hidden_layers,
            zero_init_last=False,  # allow gradients to reach the input locations immediately
        )

    def _check_belief(self, belief: DensityModel) -> LinearFF:
        if not isinstance(belief, LinearFF):
            raise TypeError(f"expected a LinearFF belief, got {type(belief).__name__}")
        if belief.features != self.dim:
            raise ValueError(f"belief dimension {belief.features} != encoder dimension {self.dim}")
        if belief.phi.batch_size() != 1 or belief.psi.batch_size() != 1:
            raise ValueError("encoders currently require a singleton LinearFF parameter batch")
        return belief

    @staticmethod
    def _coefficients(provider) -> torch.Tensor:
        values = provider()
        if hasattr(values, "to_dense"):
            values = values.to_dense()
        return values.reshape(1, -1)


class _GaussianFeatureEncoder(_LinearFFEncoder):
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
    ):
        super().__init__(dim, in_features, encoding_dim, hidden_features, num_hidden_layers)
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

    def _gaussian_belief(self, belief: DensityModel) -> LinearFF:
        belief = self._check_belief(belief)
        valid = (GaussianBasis, SeparableGaussianBasis)
        if not isinstance(belief.phi, valid) or not isinstance(belief.psi, valid):
            raise TypeError("Gaussian inner-product encoders require Gaussian belief bases")
        return belief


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
    ):
        super().__init__(
            dim, n_basis, encoding_dim, n_basis, xi=xi,
            feature_std=feature_std, hidden_features=hidden_features,
            num_hidden_layers=num_hidden_layers,
        )

    def features(self, belief: DensityModel) -> torch.Tensor:
        """Return the analytical (batch, p) feature matrix before the MLP."""
        belief = self._gaussian_belief(belief)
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
    ):
        super().__init__(
            dim, n_basis, encoding_dim, 2 * n_basis, xi=xi,
            feature_std=feature_std, hidden_features=hidden_features,
            num_hidden_layers=num_hidden_layers,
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
        belief = self._gaussian_belief(belief)
        g = self._factor_features(self.xi, belief.phi, self._coefficients(belief.a))
        h = self._factor_features(self.xi, belief.psi, self._coefficients(belief.c))
        return torch.cat((g + h, g * h), dim=-1)

    def encode(self, belief: DensityModel) -> torch.Tensor:
        return self.network(self.features(belief))


class EvaluationEncoder(_LinearFFEncoder):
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
    ):
        super().__init__(dim, n_points, encoding_dim, hidden_features, num_hidden_layers)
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


def linear_ff_moments(belief: DensityModel) -> tuple[torch.Tensor, torch.Tensor]:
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
    valid = (GaussianBasis, SeparableGaussianBasis)
    if not isinstance(belief.phi, valid) or not isinstance(belief.psi, valid):
        raise TypeError("linear_ff_moments requires Gaussian or SeparableGaussian belief bases")

    omega2 = belief.phi.Omega2(belief.psi).to_dense()  # (1, n_phi, n_psi)
    a = _LinearFFEncoder._coefficients(belief.a)  # (1, n_phi)
    c = _LinearFFEncoder._coefficients(belief.c)  # (1, n_psi)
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


class MomentEncoder(_LinearFFEncoder):
    """Encode a Gaussian LinearFF via its exact analytical mean and covariance.

    Computes the closed-form first and second moments ``(mean, cov)`` from
    ``linear_ff_moments(belief)``, extracts ``[mean / mean_scale,
    upper_tri(cov) / cov_scale]``, and maps them through an MLP. Unlike fixed
    evaluation or inner-product probe points, moment features remain well-scaled
    and informative anywhere in state space as the belief translates.
    """

    def __init__(
        self,
        dim: int,
        encoding_dim: int,
        *,
        mean_scale: float = 1.0,
        cov_scale: float = 1.0,
        hidden_features: int = 128,
        num_hidden_layers: int = 2,
    ):
        in_features = dim + dim * (dim + 1) // 2
        super().__init__(dim, in_features, encoding_dim, hidden_features, num_hidden_layers)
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
        mean, cov = linear_ff_moments(belief)
        cov_tri = cov[:, self._tri_row, self._tri_col]
        return torch.cat((mean / self.mean_scale, cov_tri / self.cov_scale), dim=-1)

    def encode(self, belief: DensityModel) -> torch.Tensor:
        return self.network(self.features(belief))
