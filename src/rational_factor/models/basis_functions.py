import math
from typing import TYPE_CHECKING

import torch
from abc import abstractmethod
from functools import lru_cache
from numpy.polynomial.legendre import leggauss

from .parameters import Parameters, FixedParameters, TrainableParameters, PositiveParameters, OneVectorParameters
from .gram import BetaGram, GaussianGram, FullGaussianGram
from .structured_matrices import Banded, DenseMatrix
from rational_factor.tools.set import Hyperrectangle

if TYPE_CHECKING:
    from .distributions import Gaussian

class Basis:
    def __init__(self, 
            dim : int, 
            batch_size : int,
            n_basis : int,
            params : tuple[Parameters, ...],
            coeffs : Parameters = None):
        '''
        Args:
            dim : int, number of dimensions
            batch_size : int, number of data points in the batch
            n_basis : int, number of basis functions
            params : list of tensors where each represents a parameter group 
            coeffs : coefficients
        '''

        self._dim = dim
        self._batch_size = batch_size
        self._n_basis = n_basis

        for i, param in enumerate(params):
            assert isinstance(param, Parameters), "Parameter at index " + str(i) + " must be a Parameters object"
        self._params = params

        if coeffs is not None:
            self.set_coeffs(coeffs)
        else:
            self.set_coeffs_to_one()

    @staticmethod
    def get_deduplicated_module_list(bases : list["Basis"]) -> list[torch.nn.Module]:
        '''
        Returns a list of unique parameters and coefficients modules from the given list of bases.
        '''
        params_seen = {}
        coeffs_seen = {}
        unique_params = []
        unique_coeffs = []
        for basis in bases:
            coeffs = basis.coeffs
            if coeffs.is_module() and id(coeffs) not in coeffs_seen:
                unique_coeffs.append(coeffs)
                coeffs_seen[id(coeffs)] = coeffs
            for module in coeffs.parameter_modules():
                if id(module) not in coeffs_seen:
                    unique_coeffs.append(module)
                    coeffs_seen[id(module)] = module
            owner = getattr(basis, "owner", None)
            if isinstance(owner, torch.nn.Module):
                if id(owner) not in params_seen:
                    unique_params.append(owner)
                    params_seen[id(owner)] = owner
                continue
            for param in basis._params:
                if param.is_module() and id(param) not in params_seen:
                    unique_params.append(param)
                    params_seen[id(param)] = param
                for module in param.parameter_modules():
                    if id(module) not in params_seen:
                        unique_params.append(module)
                        params_seen[id(module)] = module
        return unique_params, unique_coeffs

    def forward(self, y : torch.Tensor, **context : torch.Tensor):
        raise NotImplementedError("__call__ is not implemented for this basis function")

    def log_forward(self, y : torch.Tensor, **context : torch.Tensor):
        val = self.forward(y, **context)
        if bool((val < 0).any()):
            raise ValueError("log_forward requires nonnegative basis values")
        return val.clamp_min(torch.finfo(val.dtype).tiny).log()

    def __call__(self, y : torch.Tensor, **context : torch.Tensor):
        return self.forward(y, **context)

    def set_coeffs(self, coeffs : Parameters):
        assert isinstance(coeffs, Parameters), "coeffs must be a Parameters object"
        vals = coeffs()
        shape = tuple(vals.shape) if hasattr(vals, "shape") else tuple(vals.size())
        # Dense / OneVector coeffs are (batch_size, n_basis). Unbatched structured
        # vectors (e.g. TTVector) expose shape (n_basis,) when batch_size == 1.
        if shape == (self._batch_size, self._n_basis):
            pass
        elif self._batch_size == 1 and shape == (self._n_basis,):
            pass
        else:
            raise AssertionError(
                "coeffs must have shape "
                f"({self._batch_size}, {self._n_basis})"
                + (f" or ({self._n_basis},)" if self._batch_size == 1 else "")
                + f", got {shape}"
            )
        self.coeffs = coeffs
    
    def set_coeffs_to_one(self):
        dtype, device = self.dtype_device()
        self.set_coeffs(OneVectorParameters(self._n_basis, dtype=dtype, device=device))
    
    @staticmethod
    def _coeff_tensor(coeffs_vals):
        """Materialize coeffs to a dense tensor (supports structured Vectors)."""
        if hasattr(coeffs_vals, "to_dense"):
            return coeffs_vals.to_dense()
        return coeffs_vals 

    @staticmethod
    def _log_coeffs(coeffs_vals):
        """Log of nonnegative basis coefficients."""
        coeffs = Basis._coeff_tensor(coeffs_vals)
        if bool((coeffs < 0).any()):
            raise ValueError("return_log=True requires nonnegative basis coefficients")
        return torch.log(coeffs)

    def params(self):
        return self._params
    
    def dim(self):
        return self._dim
    
    def batch_size(self):
        return self._batch_size
    
    def n_basis_functions(self):
        return self._n_basis
    
    def dtype_device(self):
        p = self._params[0]
        if hasattr(p, "dtype_device"):
            return p.dtype_device()
        val = p()
        return val.dtype, val.device

    def normalized(self):
        raise NotImplementedError("normalized is not implemented for this basis function")
    
    def Omega1(self, domain: Hyperrectangle = None, return_log: bool = False):
        '''
        Computes the integral of the basis functions.
        omega[i] = <this_i, 1>

        Args:
            domain : Hyperrectangle integration domain; if None, use the full support.
                A batched domain ``(B, dim)`` yields a leading batch axis of size B.
            return_log : if True, return log integrals (only defined for nonnegative values).
        '''
        raise NotImplementedError("Omega1 is not implemented for this basis function")

    def Omega2(self, other: 'Basis', domain: Hyperrectangle = None, return_log: bool = False):
        '''
        Computes the inner product matrix of the basis functions with another basis function vector. 
        omega[i, j] = <this_i, other_j>

        Args:
            other : Basis function to compute the inner product with
            domain : Hyperrectangle integration domain; if None, use the full support.
                A batched domain ``(B, dim)`` yields a Matrix with leading batch B.
            return_log : if True, return a dense log-Gram tensor (only defined for nonnegative values).
        '''
        raise NotImplementedError("Omega2 is not implemented for this basis function")

    def Omega3(self, other1: 'Basis', other2: 'Basis', domain: Hyperrectangle = None, return_log: bool = False):
        '''
        Computes the inner product tensor of the basis functions with another basis function vector. 
        omega[i, j, k] = <this_i, other1_j, other2_k>

        Args:
            other1 : Basis function to compute the inner product with
            other2 : Basis function to compute the inner product with
            domain : Hyperrectangle integration domain; if None, use the full support.
                A batched domain ``(B, dim)`` yields a leading batch axis of size B.
            return_log : if True, return log integrals (only defined for nonnegative values).
        '''

    def Omega22(self, other: 'Basis', v : torch.Tensor = None, domain: Hyperrectangle = None, return_log: bool = False):
        '''
        Returns a Matrix of shape (batch, n_self, n_self, n_other, n_other),
        with two leading matrix-batch index axes i,j:
        omega[..., i, j, k, l] = <this_i * this_j, other_k * other_l>.

        Args:
            other : Basis function to compute the inner product with
            v : vector to contract with
            domain : Hyperrectangle integration domain; if None, use the full support.
                A batched domain ``(B, dim)`` yields a leading batch axis of size B.
            return_log : if True, return a dense log-Gram tensor (only defined for nonnegative values).
        '''

    def product_basis(self, other_basis_factors: list["Basis"]):
        """
        Returns the broadcasted (flattened) product of the basis functions in ``other_basis_factors``.

        Implementations always attach ``coeffs`` on the returned basis (including analytic
        prefactors and factor ``coeffs``).
        """
        raise NotImplementedError("product_basis is not implemented for this basis function")
    
    def marginal(self, marginal_dims : tuple[int, ...]):
        '''
        Computes the marginalized basis functions over the given dimensions

        Returns:
            A new SeparableBasis object with the marginalized dimensions
        '''
        raise NotImplementedError("marginal is not implemented for this basis function")


class NonnegativeBasis:
    pass


class SeparableBasis(Basis):
    def __init__(
        self,
        params: tuple[Parameters, ...],
        coeffs: torch.Tensor = None,
    ):
        for param in params:
            assert param().dim() == 3, "Each parameter tensor must have shape (batch_size, dim, n_basis)"
        
        param_tensor = params[0]()
        #assert param_tensor.dim() == 3, "Each parameter tensor must have shape (batch_size, dim, n_basis)"
        batch_size = param_tensor.shape[0]
        dim = param_tensor.shape[1]
        n_basis = param_tensor.shape[2]
        super().__init__(dim=dim, batch_size=batch_size, n_basis=n_basis, params=params, coeffs=coeffs)

        for param_set in self._params:
            vals = param_set()
            assert tuple(vals.shape) == (batch_size, dim, n_basis), (
                "Each parameter tensor must have shape "
                f"({batch_size}, {dim}, {n_basis}), got {tuple(vals.shape)}"
            )

    def n_params_per_basis(self):
        return len(self._params)

    @staticmethod
    def _gram_domain_bounds(
        domain: Hyperrectangle | None,
        axes: torch.Tensor,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Align domain bounds with gram params ``(*param_batch, dim, n)``.

        ``domain.low`` / ``high`` may be ``(dim,)`` or ``(batch, dim)``. Returned
        tensors keep shape ``(dim,)`` or ``(batch, dim)`` and broadcast against
        the parameter leading dims inside ``log_gram`` / ``gram``, so a domain
        batch becomes a leading batch on the Omega outputs.
        """
        if domain is None:
            return None, None
        dtype, device = axes.dtype, axes.device
        dim = axes.shape[-2]
        lows_b = torch.as_tensor(domain.low, dtype=dtype, device=device)
        highs_b = torch.as_tensor(domain.high, dtype=dtype, device=device)
        if lows_b.shape[-1] != dim or highs_b.shape[-1] != dim:
            raise ValueError(
                f"domain bounds last dim must be {dim}, got "
                f"low={tuple(lows_b.shape)} high={tuple(highs_b.shape)}"
            )
        # Single-box (dim,) already broadcasts with (*param_batch, dim, ...).
        # Batched (B, dim) introduces / aligns a leading Omega batch via
        # arithmetic broadcasting against param tensors of shape (1, dim, n)
        # or (B, dim, n).
        return lows_b, highs_b

    def Omega1_dim(self, domain: Hyperrectangle = None, return_log : bool = False, **context : torch.Tensor):
        '''
        Per-coordinate integrals of each basis function.

        Returns:
            ``(batch_size, dim, n_basis)``
        '''
        raise NotImplementedError("Omega1_dim is not implemented for this basis function")
    
    def Omega2_dim(self, other : 'Basis', domain: Hyperrectangle = None, return_log : bool = False, **context : torch.Tensor):
        '''
        Per-coordinate inner-product matrices.

        Returns:
            ``(batch_size, dim, n_basis, other.n_basis)`` with
            ``out[..., d, i, j] = <this_i, other_j>_d``, or its log when
            ``return_log=True`` (only well-defined for nonnegative entries).
        '''
        raise NotImplementedError("Omega2_dim is not implemented for this basis function")

    def Omega3_dim(self, other1 : 'Basis', other2 : 'Basis', domain: Hyperrectangle = None, return_log : bool = False, **context : torch.Tensor):
        '''
        Per-coordinate triple-product tensors.

        Returns:
            ``(batch_size, dim, n_basis, other1.n_basis, other2.n_basis)``
        '''
        raise NotImplementedError("Omega3_dim is not implemented for this basis function")

    def Omega22_dim(self, other : 'Basis', domain: Hyperrectangle = None, return_log : bool = False, **context : torch.Tensor):
        '''
        Per-coordinate grams for ``<this_i * this_j, other_k * other_l>``.

        Returns:
            ``(batch_size, dim, n_basis, n_basis, other.n_basis, other.n_basis)``
        '''
        raise NotImplementedError("Omega22_dim is not implemented for this basis function")

    def eval_dim(self, y : torch.Tensor, **context : torch.Tensor):
        '''
        Per-coordinate factor values (no product over dims, no coeffs).

        ``y`` has shape ``(batch, dim)``. Parameter tensors have leading size
        ``batch_size``; that axis is the same batch as ``y`` when parameters are
        functions of context. If the parameter leading size is ``1``, shared
        parameters broadcast over ``y``. Context is forwarded to every
        ``Parameters`` provider (static providers ignore it).

        Returns:
            ``(batch, dim, n_basis)`` (or broadcast-compatible with param batch)
        '''
        raise NotImplementedError("eval_dim is not implemented for this basis function")

    def _check_eval_batch(self, y : torch.Tensor, param_leading: int | None = None):
        assert y.dim() == 2 and y.shape[1] == self.dim(), "y must have shape (batch, dim)"
        n = y.shape[0]
        b = self.batch_size() if param_leading is None else param_leading
        assert b == n or b == 1, (
            f"y batch {n} must match parameter batch {b} (or parameter batch must be 1 for shared params)"
        )
        return n, b

    @staticmethod
    def _align_param_tensors(*tensors: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Broadcast leading dims before the trailing ``(dim, n_basis[, ...])`` axes."""
        batch = torch.broadcast_shapes(*(t.shape[:-2] for t in tensors))
        return tuple(t.expand(*batch, *t.shape[-2:]) for t in tensors)

    def Omega1(self, domain: Hyperrectangle = None, return_log: bool = False, **context : torch.Tensor):
        if return_log:
            return self.Omega1_dim(domain, return_log=True, **context).sum(dim=1) + Basis._log_coeffs(self.coeffs(**context))
        if isinstance(self, NonnegativeBasis):
            return torch.exp(self.Omega1_dim(domain, return_log=True, **context).sum(dim=1)) * self.coeffs(**context)
        return self.Omega1_dim(domain, return_log=False, **context).prod(dim=1) * self.coeffs(**context)

    def Omega2(self, other : 'Basis', domain: Hyperrectangle = None, return_log: bool = False, **context : torch.Tensor):
        if return_log:
            log_raw = self.Omega2_dim(other, domain, return_log=True, **context).sum(dim=1)
            lc0 = Basis._log_coeffs(self.coeffs(**context))
            lc1 = Basis._log_coeffs(other.coeffs(**context))
            return log_raw + lc0[:, :, None] + lc1[:, None, :]
        if isinstance(self, NonnegativeBasis) and isinstance(other, NonnegativeBasis):
            raw = torch.exp(self.Omega2_dim(other, domain, return_log=True, **context).sum(dim=1))
        else:
            raw = self.Omega2_dim(other, domain, return_log=False, **context).prod(dim=1)
        base = DenseMatrix(raw)
        return base.mul_diag_left(Basis._coeff_tensor(self.coeffs(**context))).mul_diag_right(
            Basis._coeff_tensor(other.coeffs(**context))
        )

    def Omega3(self, other1 : 'Basis', other2 : 'Basis', domain: Hyperrectangle = None, return_log: bool = False, **context : torch.Tensor):
        if return_log:
            log_core = self.Omega3_dim(other1, other2, domain, return_log=True, **context).sum(dim=1)
            lc0 = Basis._log_coeffs(self.coeffs(**context))
            lc1 = Basis._log_coeffs(other1.coeffs(**context))
            lc2 = Basis._log_coeffs(other2.coeffs(**context))
            return log_core + lc0[:, :, None, None] + lc1[:, None, :, None] + lc2[:, None, None, :]
        c0 = Basis._coeff_tensor(self.coeffs(**context))
        c1 = Basis._coeff_tensor(other1.coeffs(**context))
        c2 = Basis._coeff_tensor(other2.coeffs(**context))
        if all(isinstance(b, NonnegativeBasis) for b in (self, other1, other2)):
            core = torch.exp(self.Omega3_dim(other1, other2, domain, return_log=True, **context).sum(dim=1))
        else:
            core = self.Omega3_dim(other1, other2, domain, return_log=False, **context).prod(dim=1)
        return (
            core
            * c0[:, :, None, None]
            * c1[:, None, :, None]
            * c2[:, None, None, :]
        )

    def Omega22(self, other : 'Basis', domain: Hyperrectangle = None, return_log: bool = False, **context : torch.Tensor):
        if return_log:
            log_core = self.Omega22_dim(other, domain, return_log=True, **context).sum(dim=1)
            lc1 = Basis._log_coeffs(self.coeffs(**context))
            lc2 = Basis._log_coeffs(other.coeffs(**context))
            return (
                log_core
                + lc1[:, :, None, None, None]
                + lc1[:, None, :, None, None]
                + lc2[:, None, None, :, None]
                + lc2[:, None, None, None, :]
            )
        c1 = Basis._coeff_tensor(self.coeffs(**context))
        c2 = Basis._coeff_tensor(other.coeffs(**context))
        if isinstance(self, NonnegativeBasis) and isinstance(other, NonnegativeBasis):
            core = torch.exp(self.Omega22_dim(other, domain, return_log=True, **context).sum(dim=1))
        else:
            core = self.Omega22_dim(other, domain, return_log=False, **context).prod(dim=1)
        # (batch, self_i, self_j, other_k, other_l): two matrix batch
        # indices followed by the actual (other_k, other_l) matrix axes.
        return DenseMatrix(
            core
            * c1[:, :, None, None, None]
            * c1[:, None, :, None, None]
            * c2[:, None, None, :, None]
            * c2[:, None, None, None, :]
        )


class SeparableGaussianBasis(SeparableBasis, NonnegativeBasis):
    """Separable product of 1D normal PDFs N(x | mean, std^2)."""

    def __init__(
        self,
        mean_params : Parameters,
        std_params : PositiveParameters,
        coeffs: Parameters = None,
    ):
        super().__init__(params=(mean_params, std_params), coeffs=coeffs)

    def means_stds(self, **context : torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self._params[0](**context), self._params[1](**context)

    def forward(self, y: torch.Tensor, **context : torch.Tensor):
        out = self.eval_dim(y, **context).prod(dim=1)  # (batch, n_basis)
        return out * self.coeffs(**context)

    def log_forward(self, y: torch.Tensor, **context : torch.Tensor):
        return self.eval_dim(y, return_log=True, **context).sum(dim=1) + Basis._log_coeffs(self.coeffs(**context))

    def eval_dim(self, y: torch.Tensor, return_log: bool = False, **context : torch.Tensor):
        mu, std = self.means_stds(**context)  # (param_batch, dim, n_basis)
        self._check_eval_batch(y, param_leading=mu.shape[0])
        y_e = y[:, :, None]  # (batch, dim, 1)
        std = std.clamp_min(torch.finfo(y.dtype).eps)
        log_two_pi = y.new_tensor(2.0 * math.pi).log()
        # param_batch==1 broadcasts shared params over y's batch
        log_dim = -0.5 * (log_two_pi + 2.0 * torch.log(std) + ((y_e - mu) / std).square())
        return log_dim if return_log else torch.exp(log_dim)  # (batch, dim, n_basis)

    def supremum_bound(self, **context : torch.Tensor) -> torch.Tensor:
        """Product of per-coordinate Gaussian PDF maxima, shape ``(batch, n_basis)``.

        Each 1-D factor ``N(x | μ, σ²)`` peaks at ``x = μ`` with height
        ``(2π σ²)^{-1/2}``, so the separable product peaks at the mean with
        height ``∏_d (2π σ_d²)^{-1/2}``.
        """
        _, std = self.means_stds(**context)
        std = std.clamp_min(torch.finfo(std.dtype).eps)
        log_two_pi = std.new_tensor(2.0 * math.pi).log()
        log_sup = (-0.5 * (log_two_pi + 2.0 * torch.log(std))).sum(dim=1)
        return log_sup.exp() * self.coeffs(**context)

    def Omega1_dim(self, domain: Hyperrectangle = None, return_log: bool = False, **context : torch.Tensor):
        mu, std = self.means_stds(**context)
        lows_b, highs_b = self._gram_domain_bounds(domain, mu)
        log_val = GaussianGram.log_gram((mu,), (std,), lows=lows_b, highs=highs_b)
        return log_val if return_log else torch.exp(log_val)

    def Omega2(self, other: Basis, domain: Hyperrectangle = None, return_log: bool = False, **context: torch.Tensor):
        # Preserve the fast separable GaussianGram path for the old basis, but
        # allow mixed full/separable overlaps when a full Gaussian is involved.
        if isinstance(other, GaussianBasis):
            if domain is not None:
                raise NotImplementedError("Mixed full-Gaussian box overlaps are not implemented")
            value = other.Omega2(self, return_log=return_log, **context)
            if return_log:
                return value.transpose(-1, -2)
            return DenseMatrix(value.to_dense().transpose(-1, -2))
        return super().Omega2(other, domain=domain, return_log=return_log, **context)

    def Omega3(self, other1: Basis, other2: Basis, domain: Hyperrectangle = None,
               return_log: bool = False, **context: torch.Tensor):
        if isinstance(other1, GaussianBasis) or isinstance(other2, GaussianBasis):
            if domain is not None:
                raise NotImplementedError("Mixed full-Gaussian box overlaps are not implemented")
            return GaussianBasis._gram_integral((self, other1, other2), return_log=return_log, **context)
        return super().Omega3(other1, other2, domain=domain, return_log=return_log, **context)

    def Omega22(self, other: Basis, domain: Hyperrectangle = None, return_log: bool = False, **context: torch.Tensor):
        if isinstance(other, GaussianBasis):
            if domain is not None:
                raise NotImplementedError("Mixed full-Gaussian box overlaps are not implemented")
            value = GaussianBasis._gram_integral((self, self, other, other), return_log=return_log, **context)
            return value if return_log else DenseMatrix(value)
        return super().Omega22(other, domain=domain, return_log=return_log, **context)

    def Omega2_dim(self, other: "SeparableGaussianBasis", domain: Hyperrectangle = None, return_log: bool = False, **context : torch.Tensor):
        assert isinstance(other, SeparableGaussianBasis), "other must be SeparableGaussianBasis"
        assert self.dim() == other.dim(), "Basis functions must have the same dimension"
        mu1, std1 = self.means_stds(**context)
        if other is self:
            mu2, std2 = mu1, std1
        else:
            mu2, std2 = other.means_stds(**context)
        mu1, std1, mu2, std2 = self._align_param_tensors(mu1, std1, mu2, std2)
        lows_b, highs_b = self._gram_domain_bounds(domain, mu1)
        log_val = GaussianGram.log_gram((mu1, mu2), (std1, std2), lows=lows_b, highs=highs_b)
        return log_val if return_log else torch.exp(log_val)

    def Omega3_dim(
        self,
        other1: "SeparableGaussianBasis",
        other2: "SeparableGaussianBasis",
        domain: Hyperrectangle = None,
        return_log: bool = False,
        **context : torch.Tensor,
    ):
        assert isinstance(other1, SeparableGaussianBasis), "other1 must be SeparableGaussianBasis"
        assert isinstance(other2, SeparableGaussianBasis), "other2 must be SeparableGaussianBasis"
        assert self.dim() == other1.dim() == other2.dim(), "Basis functions must have the same dimension"
        mu1, std1 = self.means_stds(**context)
        mu2, std2 = other1.means_stds(**context)
        mu3, std3 = other2.means_stds(**context)
        mu1, std1, mu2, std2, mu3, std3 = self._align_param_tensors(mu1, std1, mu2, std2, mu3, std3)
        lows_b, highs_b = self._gram_domain_bounds(domain, mu1)
        log_val = GaussianGram.log_gram((mu1, mu2, mu3), (std1, std2, std3), lows=lows_b, highs=highs_b)
        return log_val if return_log else torch.exp(log_val)

    def Omega22_dim(self, other: "SeparableGaussianBasis", domain: Hyperrectangle = None, return_log: bool = False, **context : torch.Tensor):
        assert isinstance(other, SeparableGaussianBasis), "other must be SeparableGaussianBasis"
        assert self.dim() == other.dim(), "Basis functions must have the same dimension"
        mu1, std1 = self.means_stds(**context)
        mu2, std2 = other.means_stds(**context)
        mu1, std1, mu2, std2 = self._align_param_tensors(mu1, std1, mu2, std2)
        lows_b, highs_b = self._gram_domain_bounds(domain, mu1)
        log_val = GaussianGram.log_gram((mu1, mu1, mu2, mu2), (std1, std1, std2, std2), lows=lows_b, highs=highs_b)
        return log_val if return_log else torch.exp(log_val)

    def marginal(self, marginal_dims: tuple[int, ...]) -> "SeparableGaussianBasis":
        dims = tuple(marginal_dims)
        assert all(0 <= i < self.dim() for i in dims), "marginal_dims must be in [0, d)"
        mu, std = self.means_stds()
        return SeparableGaussianBasis(
            mean_params=FixedParameters(mu[:, dims, :]),
            std_params=FixedParameters(std[:, dims, :]),
            coeffs=FixedParameters(Basis._coeff_tensor(self.coeffs())),
        )


class GaussianBasis(Basis, NonnegativeBasis):
    """Full-covariance Gaussian PDF basis with nonnegative coefficient amplitudes.

    mean_params:       Parameters returning (batch, n_basis, dim)
    covariance_params: Parameters returning (batch, n_basis, dim, dim) SPD matrices
    coeffs:            Parameters returning (batch, n_basis) or (n_basis,) for batch=1

    Basis function i equals coeffs[..., i] * N(x | mean_i, covariance_i).
    Coefficients and Gaussian parameters are kept as Parameters providers, so
    expressions computed from trainable inputs retain their computation graphs.
    """

    def __init__(self, mean_params: Parameters, covariance_params: Parameters,
                 coeffs: Parameters = None):
        if not isinstance(mean_params, Parameters) or not isinstance(covariance_params, Parameters):
            raise TypeError("mean_params and covariance_params must be Parameters")
        mean, covariance = mean_params(), covariance_params()
        if mean.ndim != 3:
            raise ValueError("mean_params() must have shape (batch, n_basis, dim)")
        batch, n_basis, dim = mean.shape
        if covariance.shape != (batch, n_basis, dim, dim):
            raise ValueError("covariance_params() must have shape (batch, n_basis, dim, dim)")
        super().__init__(dim=dim, batch_size=batch, n_basis=n_basis,
                         params=(mean_params, covariance_params), coeffs=coeffs)

    def means_covariances(self, **context: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean = self._params[0](**context)
        covariance = self._params[1](**context)
        if hasattr(covariance, "to_dense"):
            covariance = covariance.to_dense()
        return mean, covariance

    def _gaussian_parameters(self, **context: torch.Tensor):
        mean, covariance = self.means_covariances(**context)
        coeffs = Basis._coeff_tensor(self.coeffs(**context))
        if coeffs.ndim == 1:
            coeffs = coeffs.unsqueeze(0)
        return mean, covariance, coeffs

    @staticmethod
    def _extract(other: Basis, **context: torch.Tensor):
        """Return aligned (batch, n_basis, dim), (batch, n_basis, dim, dim), amplitudes."""
        if isinstance(other, GaussianBasis):
            return other._gaussian_parameters(**context)
        if isinstance(other, SeparableGaussianBasis):
            mean, std = other.means_stds(**context)
            covariance = torch.diag_embed(std.transpose(-1, -2).square())
            coeffs = Basis._coeff_tensor(other.coeffs(**context))
            if coeffs.ndim == 1:
                coeffs = coeffs.unsqueeze(0)
            return mean.transpose(-1, -2), covariance, coeffs
        raise TypeError("expected GaussianBasis or SeparableGaussianBasis")

    def _log_pdf(self, y: torch.Tensor, **context: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean, covariance, coeffs = self._gaussian_parameters(**context)
        if y.ndim != 2 or y.shape[-1] != self.dim():
            raise ValueError(f"y must have shape (n_data, {self.dim()})")
        if mean.shape[0] not in (1, y.shape[0]):
            raise ValueError("basis batch must be 1 or equal to y's leading batch")
        delta = y[:, None, :] - mean
        chol = torch.linalg.cholesky(covariance)
        solve = torch.cholesky_solve(delta[..., None], chol).squeeze(-1)
        log_pdf = -0.5 * (
            self.dim() * math.log(2 * math.pi)
            + 2 * torch.log(torch.diagonal(chol, dim1=-2, dim2=-1)).sum(-1)
            + (delta * solve).sum(-1)
        )
        return log_pdf, coeffs

    def forward(self, y: torch.Tensor, **context: torch.Tensor) -> torch.Tensor:
        log_pdf, coeffs = self._log_pdf(y, **context)
        return log_pdf.exp() * coeffs

    def log_forward(self, y: torch.Tensor, **context: torch.Tensor) -> torch.Tensor:
        log_pdf, coeffs = self._log_pdf(y, **context)
        return log_pdf + Basis._log_coeffs(coeffs)

    def supremum_bound(self, **context: torch.Tensor) -> torch.Tensor:
        """Exact per-component Gaussian maxima, shape (batch, n_basis)."""
        _, covariance, coeffs = self._gaussian_parameters(**context)
        chol = torch.linalg.cholesky(covariance)
        log_peak = -0.5 * self.dim() * math.log(2 * math.pi) - (
            torch.log(torch.diagonal(chol, dim1=-2, dim2=-1)).sum(-1)
        )
        return log_peak.exp() * coeffs

    def Omega1(self, domain: Hyperrectangle = None, return_log: bool = False, **context: torch.Tensor):
        if domain is not None:
            raise NotImplementedError("Box integrals of full-covariance Gaussians require a multivariate normal CDF")
        if return_log:
            return Basis._log_coeffs(self.coeffs(**context))
        return Basis._coeff_tensor(self.coeffs(**context))

    @staticmethod
    def _gram_integral(bases: tuple[Basis, ...], return_log: bool = False, **context: torch.Tensor) -> torch.Tensor:
        """Delegate Gaussian product integration to FullGaussianGram."""
        if any(b.dim() != bases[0].dim() for b in bases):
            raise ValueError("all Gaussian bases must have the same dimension")
        return FullGaussianGram.gram(
            *(GaussianBasis._extract(b, **context) for b in bases),
            return_log=return_log,
        )

    def Omega2(self, other: Basis, domain: Hyperrectangle = None, return_log: bool = False, **context: torch.Tensor):
        if domain is not None:
            raise NotImplementedError("Box integrals of full-covariance Gaussians are not implemented")
        value = self._gram_integral((self, other), return_log=return_log, **context)
        return value if return_log else DenseMatrix(value)

    def Omega3(self, other1: Basis, other2: Basis, domain: Hyperrectangle = None,
               return_log: bool = False, **context: torch.Tensor):
        if domain is not None:
            raise NotImplementedError("Box integrals of full-covariance Gaussians are not implemented")
        return self._gram_integral((self, other1, other2), return_log=return_log, **context)

    def Omega22(self, other: Basis, domain: Hyperrectangle = None, return_log: bool = False, **context: torch.Tensor):
        if domain is not None:
            raise NotImplementedError("Box integrals of full-covariance Gaussians are not implemented")
        value = self._gram_integral((self, self, other, other), return_log=return_log, **context)
        return value if return_log else DenseMatrix(value)

    def marginal(self, marginal_dims: tuple[int, ...]) -> "GaussianBasis":
        dims = tuple(marginal_dims)
        if not dims or len(set(dims)) != len(dims) or any(i < 0 or i >= self.dim() for i in dims):
            raise ValueError("marginal_dims must contain unique indices in [0, dim)")
        mean, covariance, coeffs = self._gaussian_parameters()
        return GaussianBasis(
            FixedParameters(mean[..., list(dims)]),
            FixedParameters(covariance[..., list(dims), :][..., :, list(dims)]),
            FixedParameters(coeffs),
        )

    def propagate_through(self, joint: "Gaussian", **context: torch.Tensor) -> "GaussianBasis":
        r"""Return eta_i(x) = integral joint(x,y) * self_i(y) dy.

        ``joint`` is a normalized full Gaussian on [x,y], with both x and y
        of dimension ``self.dim()``. It exposes mean and cov, as in
        ``rational_factor.models.distributions.Gaussian``. A PyTorch Gaussian
        with ``covariance_matrix`` instead of ``cov`` also works.

        Each resulting basis function is exactly a full-covariance Gaussian PDF
        multiplied by its Gaussian evidence coefficient. All outputs preserve
        gradients from both the input basis and the joint Gaussian.
        """
        if not hasattr(joint, "mean"):
            raise TypeError("joint must expose a mean tensor")
        joint_mean = joint.mean
        if callable(joint_mean):
            joint_mean = joint_mean()
        if hasattr(joint, "cov"):
            joint_cov = joint.cov
        elif hasattr(joint, "covariance_matrix"):
            joint_cov = joint.covariance_matrix
        else:
            raise TypeError("joint must expose cov or covariance_matrix")
        if callable(joint_cov):
            joint_cov = joint_cov()
        d = self.dim()
        if joint_mean.ndim == 1:
            joint_mean = joint_mean.unsqueeze(0)
        if joint_cov.ndim == 2:
            joint_cov = joint_cov.unsqueeze(0)
        if joint_mean.ndim != 2 or joint_mean.shape[-1] != 2 * d:
            raise ValueError(f"joint.mean must have shape (batch, {2*d})")
        if joint_cov.ndim != 3 or joint_cov.shape[-2:] != (2*d, 2*d):
            raise ValueError(f"joint.cov must have shape (batch, {2*d}, {2*d})")

        basis_mean, basis_cov, coeffs = self._gaussian_parameters(**context)
        batch = torch.broadcast_shapes(
            (basis_mean.shape[0],), (joint_mean.shape[0],), (joint_cov.shape[0],)
        )[0]
        joint_mean = joint_mean.expand(batch, -1)
        joint_cov = joint_cov.expand(batch, -1, -1)
        basis_mean = basis_mean.expand(batch, -1, -1)
        basis_cov = basis_cov.expand(batch, -1, -1, -1)
        coeffs = coeffs.expand(batch, -1)
        mx, my = joint_mean[:, :d], joint_mean[:, d:]
        sxx = joint_cov[:, :d, :d]
        sxy = joint_cov[:, :d, d:]
        syx = joint_cov[:, d:, :d]
        syy = joint_cov[:, d:, d:]

        innovation = syy[:, None, :, :] + basis_cov
        chol = torch.linalg.cholesky(innovation)
        delta = basis_mean - my[:, None, :]
        inv_delta = torch.cholesky_solve(delta[..., None], chol).squeeze(-1)
        inv_syx = torch.cholesky_solve(
            syx[:, None].expand(batch, basis_mean.shape[1], d, d), chol
        )
        eta_mean = mx[:, None, :] + torch.matmul(
            sxy[:, None], inv_delta[..., None]
        ).squeeze(-1)
        eta_cov = sxx[:, None] - torch.matmul(sxy[:, None], inv_syx)
        eta_cov = (eta_cov + eta_cov.transpose(-1, -2)) * 0.5
        log_evidence = -0.5 * (
            d * math.log(2 * math.pi)
            + 2 * torch.log(torch.diagonal(chol, dim1=-2, dim2=-1)).sum(-1)
            + (delta * inv_delta).sum(-1)
        )
        eta_coeffs = coeffs * log_evidence.exp()
        return GaussianBasis(
            FixedParameters(eta_mean),
            FixedParameters(eta_cov),
            FixedParameters(eta_coeffs),
        )

    def domination_bounds(self, denominator: "GaussianBasis", **context: torch.Tensor) -> torch.Tensor:
        r"""Exact L_i = inf_{x in R^dim} self_i(x) / denominator_i(x).

        Output has shape (batch, n_basis), including coefficient amplitudes.
        Return zero if the log-ratio is unbounded below, and +inf if a
        denominator has zero amplitude and its numerator is positive.
        """
        if not isinstance(denominator, GaussianBasis):
            raise TypeError("denominator must be GaussianBasis")
        if self.dim() != denominator.dim() or self.n_basis_functions() != denominator.n_basis_functions():
            raise ValueError("both Gaussian bases must have matching dimension and basis count")
        mu_a, cov_a, amp_a = self._gaussian_parameters(**context)
        mu_b, cov_b, amp_b = denominator._gaussian_parameters(**context)
        batch = torch.broadcast_shapes((mu_a.shape[0],), (mu_b.shape[0],))[0]
        mu_a, cov_a, amp_a = mu_a.expand(batch, -1, -1), cov_a.expand(batch, -1, -1, -1), amp_a.expand(batch, -1)
        mu_b, cov_b, amp_b = mu_b.expand(batch, -1, -1), cov_b.expand(batch, -1, -1, -1), amp_b.expand(batch, -1)
        if bool((amp_a < 0).any()) or bool((amp_b < 0).any()):
            raise ValueError("Gaussian coefficients must be nonnegative")

        chol_a = torch.linalg.cholesky(cov_a)
        chol_b = torch.linalg.cholesky(cov_b)
        pa = torch.cholesky_inverse(chol_a)
        pb = torch.cholesky_inverse(chol_b)
        ha = torch.matmul(pa, mu_a[..., None]).squeeze(-1)
        hb = torch.matmul(pb, mu_b[..., None]).squeeze(-1)
        H = pb - pa
        H = 0.5 * (H + H.transpose(-1, -2))
        b = ha - hb
        c = (
            torch.log(amp_a.clamp_min(torch.finfo(amp_a.dtype).tiny))
            - torch.log(amp_b.clamp_min(torch.finfo(amp_b.dtype).tiny))
            + torch.log(torch.diagonal(chol_b, dim1=-2, dim2=-1)).sum(-1)
            - torch.log(torch.diagonal(chol_a, dim1=-2, dim2=-1)).sum(-1)
            + 0.5 * ((mu_b * hb).sum(-1) - (mu_a * ha).sum(-1))
        )

        # Classify the quadratic using a detached eigendecomposition. Its
        # eigenvectors are used only to construct a null-space projector; the
        # actual minimizer uses a differentiable linear solve. This avoids the
        # undefined eigenvector gradients of repeated/identical eigenvalues.
        eig, vec = torch.linalg.eigh(H.detach())
        eps = torch.finfo(H.dtype).eps
        scale = torch.maximum(
            torch.ones_like(eig[..., :1]),
            torch.maximum(pa.detach().abs().amax(dim=(-2, -1)),
                          pb.detach().abs().amax(dim=(-2, -1)))[..., None],
        )
        tol = 64 * eps * scale
        null = eig.abs() <= tol
        negative = (eig < -tol).any(-1)
        null_vec = vec * null[..., None, :]
        null_projector = null_vec @ vec.transpose(-1, -2)
        null_component = (null_projector @ b[..., None]).squeeze(-1)
        b_scale = torch.maximum(torch.ones_like(b[..., :1]), b.detach().norm(dim=-1, keepdim=True))
        bad_null = (null_component.abs() > 64 * eps * b_scale).any(-1)
        feasible = ~negative & ~bad_null

        # H + P_null is SPD whenever H is PSD: it acts like H on the range
        # and like the identity on its nullspace, yielding the exact
        # pseudoinverse quadratic after projecting b onto Range(H).
        safe_h = H + null_projector
        eye = torch.eye(self.dim(), dtype=H.dtype, device=H.device)
        safe_h = torch.where(feasible[..., None, None], safe_h, eye)
        safe_b = torch.where(feasible[..., None], b - null_component, torch.zeros_like(b))
        minimizer = torch.linalg.solve(safe_h, safe_b[..., None]).squeeze(-1)
        quadratic = (safe_b * minimizer).sum(-1)
        bound = torch.where(feasible, (c - 0.5 * quadratic).exp(), torch.zeros_like(c))
        bound = torch.where(amp_b == 0, torch.full_like(bound, math.inf), bound)
        bound = torch.where((amp_a == 0) & (amp_b > 0), torch.zeros_like(bound), bound)
        return bound


class BetaBasis(SeparableBasis, NonnegativeBasis):
    """Separable product of normalized 1D Beta PDFs on (0, 1)."""

    def __init__(
        self,
        alpha_params: PositiveParameters,
        beta_params: PositiveParameters,
        coeffs: Parameters = None,
        eps: float = 1e-6,
    ):
        super().__init__(params=(alpha_params, beta_params), coeffs=coeffs)
        self.eps = eps

    def alphas_betas(self, **context : torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self._params[0](**context), self._params[1](**context)

    def forward(self, y: torch.Tensor, **context : torch.Tensor):
        out = self.eval_dim(y, **context).prod(dim=1)  # (batch, n_basis)
        return out * self.coeffs(**context)

    def eval_dim(self, y: torch.Tensor, **context : torch.Tensor):
        alpha, beta = self.alphas_betas(**context)  # (param_batch, dim, n_basis)
        self._check_eval_batch(y, param_leading=alpha.shape[0])
        y_c = y.clamp(self.eps, 1.0 - self.eps)[:, :, None]  # (batch, dim, 1)
        log_dim = (
            (alpha - 1.0) * torch.log(y_c)
            + (beta - 1.0) * torch.log1p(-y_c)
            - BetaGram.log_beta(alpha, beta)
        )
        return torch.exp(log_dim)  # (batch, dim, n_basis)

    def supremum_bound(self, **context : torch.Tensor) -> torch.Tensor:
        """Product of per-coordinate Beta PDF suprema, shape ``(batch, n_basis)``."""
        alpha, beta = self.alphas_betas(**context)
        a1 = (alpha - 1.0).clamp(min=0.0)
        b1 = (beta - 1.0).clamp(min=0.0)
        s = a1 + b1

        # 0 log 0 = 0 with zero subgradient; torch.xlogy(0,0) has NaN grads.
        def _xlogx(x: torch.Tensor) -> torch.Tensor:
            safe = torch.where(x > 0, x, torch.ones_like(x))
            return torch.where(x > 0, x * torch.log(safe), torch.zeros_like(x))

        log_sup = _xlogx(a1) + _xlogx(b1) - _xlogx(s) - BetaGram.log_beta(alpha, beta)
        finite = (alpha >= 1.0) & (beta >= 1.0)
        log_sup = torch.where(finite, log_sup, torch.full_like(log_sup, math.inf))
        return log_sup.sum(dim=1).exp() * self.coeffs(**context)

    def Omega1_dim(self, domain: Hyperrectangle = None, return_log: bool = False, **context : torch.Tensor):
        alpha, beta = self.alphas_betas(**context)
        lows_b, highs_b = self._gram_domain_bounds(domain, alpha)
        log_val = BetaGram.log_gram((alpha,), (beta,), lows=lows_b, highs=highs_b)
        return log_val if return_log else torch.exp(log_val)

    def Omega2_dim(self, other: "BetaBasis", domain: Hyperrectangle = None, return_log: bool = False, **context : torch.Tensor):
        assert isinstance(other, BetaBasis), "other must be BetaBasis"
        assert self.dim() == other.dim(), "Basis functions must have the same dimension"
        a1, b1 = self.alphas_betas(**context)
        a2, b2 = other.alphas_betas(**context)
        a1, b1, a2, b2 = self._align_param_tensors(a1, b1, a2, b2)
        lows_b, highs_b = self._gram_domain_bounds(domain, a1)
        log_val = BetaGram.log_gram((a1, a2), (b1, b2), lows=lows_b, highs=highs_b)
        return log_val if return_log else torch.exp(log_val)

    def Omega3_dim(
        self,
        other1: "BetaBasis",
        other2: "BetaBasis",
        domain: Hyperrectangle = None,
        return_log: bool = False,
        **context : torch.Tensor,
    ):
        assert isinstance(other1, BetaBasis), "other1 must be BetaBasis"
        assert isinstance(other2, BetaBasis), "other2 must be BetaBasis"
        assert self.dim() == other1.dim() == other2.dim(), "Basis functions must have the same dimension"
        a1, b1 = self.alphas_betas(**context)
        a2, b2 = other1.alphas_betas(**context)
        a3, b3 = other2.alphas_betas(**context)
        a1, b1, a2, b2, a3, b3 = self._align_param_tensors(a1, b1, a2, b2, a3, b3)
        lows_b, highs_b = self._gram_domain_bounds(domain, a1)
        log_val = BetaGram.log_gram((a1, a2, a3), (b1, b2, b3), lows=lows_b, highs=highs_b)
        return log_val if return_log else torch.exp(log_val)

    def Omega22_dim(self, other: "BetaBasis", domain: Hyperrectangle = None, return_log: bool = False, **context : torch.Tensor):
        assert isinstance(other, BetaBasis), "other must be BetaBasis"
        assert self.dim() == other.dim(), "Basis functions must have the same dimension"
        a1, b1 = self.alphas_betas(**context)
        a2, b2 = other.alphas_betas(**context)
        a1, b1, a2, b2 = self._align_param_tensors(a1, b1, a2, b2)
        lows_b, highs_b = self._gram_domain_bounds(domain, a1)
        log_val = BetaGram.log_gram((a1, a1, a2, a2), (b1, b1, b2, b2), lows=lows_b, highs=highs_b)
        return log_val if return_log else torch.exp(log_val)

    def marginal(self, marginal_dims: tuple[int, ...]) -> "BetaBasis":
        dims = tuple(marginal_dims)
        assert all(0 <= i < self.dim() for i in dims), "marginal_dims must be in [0, d)"
        alpha, beta = self.alphas_betas()
        return BetaBasis(
            alpha_params=alpha[:, dims, :],
            beta_params=beta[:, dims, :],
            coeffs=self.coeffs(),
            eps=self.eps,
        )


class GaussianKernelBasis(SeparableBasis, NonnegativeBasis):
    """Separable isotropic Gaussian kernels N(x_r | mean, std^2) per coordinate."""

    def __init__(
        self,
        mean_params: Parameters,
        std_params: PositiveParameters,
        coeffs: Parameters = None,
    ):
        super().__init__(params=(mean_params, std_params), coeffs=coeffs)

    def means_stds(self, **context : torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self._params[0](**context), self._params[1](**context)

    def forward(self, y: torch.Tensor, ignore_coeffs: bool = False, **context : torch.Tensor):
        out = self.eval_dim(y, **context).prod(dim=1)  # (batch, n_basis)
        if not ignore_coeffs:
            out = out * self.coeffs(**context)
        return out

    def eval_dim(self, y: torch.Tensor, **context : torch.Tensor):
        mu, std = self.means_stds(**context)  # (param_batch, dim, n_basis)
        self._check_eval_batch(y, param_leading=mu.shape[0])
        y_e = y[:, :, None]  # (batch, dim, 1)
        std = std.clamp_min(torch.finfo(y.dtype).eps)
        log_two_pi = y.new_tensor(2.0 * math.pi).log()
        log_dim = -0.5 * (log_two_pi + 2.0 * torch.log(std) + ((y_e - mu) / std).square())
        return torch.exp(log_dim)  # (batch, dim, n_basis)

    def Omega1_dim(self, domain: Hyperrectangle = None, return_log: bool = False, **context : torch.Tensor):
        mu, std = self.means_stds(**context)
        lows_b, highs_b = self._gram_domain_bounds(domain, mu)
        log_val = GaussianGram.log_gram((mu,), (std,), lows=lows_b, highs=highs_b)
        return log_val if return_log else torch.exp(log_val)

    def Omega2_dim(self, other: "GaussianKernelBasis", domain: Hyperrectangle = None, return_log: bool = False, **context : torch.Tensor):
        assert isinstance(other, GaussianKernelBasis), "other must be GaussianKernelBasis"
        assert self.dim() == other.dim(), "Basis functions must have the same dimension"
        mu1, std1 = self.means_stds(**context)
        mu2, std2 = other.means_stds(**context)
        mu1, std1, mu2, std2 = self._align_param_tensors(mu1, std1, mu2, std2)
        lows_b, highs_b = self._gram_domain_bounds(domain, mu1)
        log_val = GaussianGram.log_gram((mu1, mu2), (std1, std2), lows=lows_b, highs=highs_b)
        return log_val if return_log else torch.exp(log_val)

    def Omega3_dim(
        self,
        other1: "GaussianKernelBasis",
        other2: "GaussianKernelBasis",
        domain: Hyperrectangle = None,
        return_log: bool = False,
        **context : torch.Tensor,
    ):
        assert isinstance(other1, GaussianKernelBasis), "other1 must be GaussianKernelBasis"
        assert isinstance(other2, GaussianKernelBasis), "other2 must be GaussianKernelBasis"
        assert self.dim() == other1.dim() == other2.dim(), "Basis functions must have the same dimension"
        mu1, std1 = self.means_stds(**context)
        mu2, std2 = other1.means_stds(**context)
        mu3, std3 = other2.means_stds(**context)
        mu1, std1, mu2, std2, mu3, std3 = self._align_param_tensors(mu1, std1, mu2, std2, mu3, std3)
        lows_b, highs_b = self._gram_domain_bounds(domain, mu1)
        log_val = GaussianGram.log_gram((mu1, mu2, mu3), (std1, std2, std3), lows=lows_b, highs=highs_b)
        return log_val if return_log else torch.exp(log_val)

    def Omega22_dim(self, other: "GaussianKernelBasis", domain: Hyperrectangle = None, return_log: bool = False, **context : torch.Tensor):
        assert isinstance(other, GaussianKernelBasis), "other must be GaussianKernelBasis"
        assert self.dim() == other.dim(), "Basis functions must have the same dimension"
        mu1, std1 = self.means_stds(**context)
        mu2, std2 = other.means_stds(**context)
        mu1, std1, mu2, std2 = self._align_param_tensors(mu1, std1, mu2, std2)
        lows_b, highs_b = self._gram_domain_bounds(domain, mu1)
        log_val = GaussianGram.log_gram((mu1, mu1, mu2, mu2), (std1, std1, std2, std2), lows=lows_b, highs=highs_b)
        return log_val if return_log else torch.exp(log_val)

    def marginal(self, marginal_dims: tuple[int, ...]) -> "GaussianKernelBasis":
        dims = tuple(marginal_dims)
        assert all(0 <= i < self.dim() for i in dims), "marginal_dims must be in [0, d)"
        mu, std = self.means_stds()
        return GaussianKernelBasis(
            mean_params=mu[:, dims, :],
            std_params=std[:, dims, :],
            coeffs=self.coeffs(),
        )


class BSpline1DBasis(Basis, NonnegativeBasis):
    """Uniform B-splines on [0, 1].

    ``cellwise=False``:
        Open-uniform degree-``p`` B-splines with ``n_basis = n_cells + degree``.

    ``cellwise=True``:
        Independent degree-p Bernstein basis on every cell (used by products/shifts).
    """

    def __init__(
        self,
        n_cells: int,
        degree: int = 3,
        batch_size: int = 1,
        coeffs: Parameters = None,
        *,
        dtype: torch.dtype = torch.float32,
        device: torch.device | None = None,
        cellwise: bool = False,
    ):
        if degree < 0:
            raise ValueError("degree must be nonnegative")
        if n_cells < 1:
            raise ValueError("n_cells must be at least 1")
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")

        self._degree = int(degree)
        self._n_cells = int(n_cells)
        self._cellwise = bool(cellwise)
        self._breaks = torch.linspace(0.0, 1.0, n_cells + 1, dtype=dtype, device=device)

        if cellwise:
            self._n_basis = n_cells * (degree + 1)
            self._knots = self.cellwise_knots(n_cells, degree, dtype=dtype, device=device)
            self._mass = torch.full((self._n_basis,), 1.0 / self._n_basis, dtype=dtype, device=device)
            self._gram = None
        else:
            self._n_basis = n_cells + degree
            self._knots = self.open_uniform_knots(self._n_basis, degree, dtype=dtype, device=device)
            self._mass = self.basis_mass(self._knots, degree)
            self._gram = self._pack_banded(self._cell_gram())

        super().__init__(dim=1, batch_size=batch_size, n_basis=self._n_basis, params=(), coeffs=coeffs)

    # ------------------------------------------------------------------
    # Knot / evaluation primitives
    # ------------------------------------------------------------------

    @staticmethod
    def open_uniform_knots(
        n_basis: int,
        degree: int,
        *,
        dtype: torch.dtype = torch.float32,
        device: torch.device | None = None,
    ) -> torch.Tensor:
        """Open-uniform knot vector on ``[0, 1]`` with ``n_basis`` degree-``degree`` B-splines."""
        if degree < 0:
            raise ValueError("degree must be nonnegative")
        if n_basis < degree + 1:
            raise ValueError("n_basis must be at least degree + 1")
        n_spans = n_basis - degree
        breaks = torch.linspace(0.0, 1.0, n_spans + 1, dtype=dtype, device=device)
        return torch.cat([
            torch.zeros(degree + 1, dtype=dtype, device=device),
            breaks[1:-1],
            torch.ones(degree + 1, dtype=dtype, device=device),
        ])

    @staticmethod
    def open_knots_from_breaks(
        breaks: torch.Tensor,
        degree: int = 1,
    ) -> torch.Tensor:
        """Open knot vector with endpoint multiplicity ``degree + 1`` from ordered breaks."""
        if breaks.ndim != 1 or breaks.numel() < 2:
            raise ValueError("breaks must be a 1D tensor with at least two knots")
        return torch.cat([breaks[:1].repeat(degree), breaks, breaks[-1:].repeat(degree)])

    @staticmethod
    def cellwise_knots(
        n_cells: int,
        degree: int,
        *,
        dtype: torch.dtype = torch.float32,
        device: torch.device | None = None,
    ) -> torch.Tensor:
        """Degree-p Bernstein block independently on every cell."""
        breaks = torch.linspace(0.0, 1.0, n_cells + 1, dtype=dtype, device=device)
        return breaks.repeat_interleave(degree + 1)

    @staticmethod
    def basis_mass(knots: torch.Tensor, degree: int) -> torch.Tensor:
        """Exact integrals ``∫ N_{i,p}`` via ``(t_{i+p+1} - t_i) / (p + 1)``."""
        n_basis = knots.numel() - degree - 1
        return (knots[degree + 1 : degree + 1 + n_basis] - knots[:n_basis]) / (degree + 1.0)

    @staticmethod
    def eval_basis(
        x: torch.Tensor,
        knots: torch.Tensor,
        degree: int,
        n_basis: int,
    ) -> torch.Tensor:
        """Cox–de Boor evaluation of every B-spline at ``x``.

        ``x`` has shape ``(n,)``. Returns ``(n, n_basis)``. Values outside the
        knot support are zero (``x`` is clamped to the support for stability).
        """
        x = x.reshape(-1)
        t = knots
        p = degree
        n = n_basis - 1
        lo = float(t[p].detach())
        hi = float(t[n + 1].detach())
        x = torch.nan_to_num(x, nan=0.5 * (lo + hi), posinf=hi, neginf=lo).clamp(lo, hi)

        span = torch.searchsorted(t, x, right=True) - 1
        span = torch.where(x >= t[n + 1], torch.full_like(span, n), span)
        span = span.clamp(p, n)

        N_curr = torch.ones(x.shape[0], 1, dtype=x.dtype, device=x.device)
        eps = torch.finfo(x.dtype).eps
        for j in range(1, p + 1):
            ks = torch.arange(1, j + 1, device=x.device)
            left = x.unsqueeze(1) - t[span.unsqueeze(1) + 1 - ks]
            right = t[span.unsqueeze(1) + ks] - x.unsqueeze(1)
            cols: list[torch.Tensor] = []
            saved = torch.zeros_like(x)
            for r in range(j):
                den = right[:, r] + left[:, j - 1 - r]
                tmp = torch.where(den.abs() > eps, N_curr[:, r] / den, torch.zeros_like(den))
                cols.append(saved + right[:, r] * tmp)
                saved = left[:, j - 1 - r] * tmp
            cols.append(saved)
            N_curr = torch.stack(cols, dim=1)

        idx = span.unsqueeze(1) - p + torch.arange(p + 1, device=x.device)
        idx = idx.clamp(0, n_basis - 1)
        return x.new_zeros(x.shape[0], n_basis).scatter(1, idx, N_curr)

    # ------------------------------------------------------------------
    # Properties / evaluation
    # ------------------------------------------------------------------

    @property
    def cellwise(self) -> bool:
        return self._cellwise

    @property
    def degree(self) -> int:
        return self._degree

    @property
    def bandwidth(self) -> int:
        return self._degree

    @property
    def n_cells(self) -> int:
        return self._n_cells

    @property
    def knots(self) -> torch.Tensor:
        return self._knots

    @property
    def breakpoints(self) -> torch.Tensor:
        return self._breaks

    @property
    def mass(self) -> torch.Tensor:
        return self._mass

    def dtype_device(self):
        return self._knots.dtype, self._knots.device

    def eval(self, y: torch.Tensor) -> torch.Tensor:
        """Evaluate all B-splines. ``y`` is ``(n,)`` or ``(n, 1)``; returns ``(n, n_basis)``."""
        y = torch.as_tensor(y, dtype=self._knots.dtype, device=self._knots.device)
        return self.eval_basis(y.reshape(-1), self._knots, self._degree, self._n_basis)

    def forward(self, y: torch.Tensor, **context: torch.Tensor) -> torch.Tensor:
        vals = self.eval(y)
        n = vals.shape[0]
        b = self.batch_size()
        if b not in (1, n):
            raise ValueError(f"y batch {n} must match parameter batch {b} (or batch must be 1)")
        return vals * self.coeffs(**context)

    def _cell_gram(self, lo: float | torch.Tensor = 0.0, hi: float | torch.Tensor = 1.0) -> torch.Tensor:
        """Dense ``∫_{[lo,hi]} N_i N_j`` via cellwise Gauss–Legendre (exact for degree ``2p``)."""
        if self._cellwise:
            raise NotImplementedError("Gram is only defined for open-uniform (non-cellwise) bases")
        p, m = self._degree, self._n_basis
        dtype, device = self.dtype_device()
        qx, qw = leggauss(p + 1)
        qx = torch.as_tensor(qx, dtype=dtype, device=device)
        qw = torch.as_tensor(qw, dtype=dtype, device=device)
        lo_t = torch.as_tensor(lo, dtype=dtype, device=device).reshape(())
        hi_t = torch.as_tensor(hi, dtype=dtype, device=device).reshape(())
        left = torch.maximum(self._breaks[:-1], lo_t)
        right = torch.minimum(self._breaks[1:], hi_t)
        half = (0.5 * (right - left)).clamp(min=0.0)
        mid = 0.5 * (right + left)
        x = mid[:, None] + half[:, None] * qx[None, :]
        N = self.eval_basis(x.reshape(-1), self._knots, p, m).reshape(self._n_cells, -1, m)
        w = (half[:, None] * qw[None, :]).unsqueeze(-1)
        G = torch.einsum("cqi,cqj->ij", N * w, N)
        return 0.5 * (G + G.T)

    def _pack_banded(self, G: torch.Tensor) -> Banded:
        p, m = self._degree, self._n_basis
        offsets = torch.arange(-p, p + 1, device=G.device)
        data = G.new_zeros(2 * p + 1, m)
        for r, off in enumerate(range(-p, p + 1)):
            diag = G.diagonal(offset=-off)
            if off >= 0:
                data[r, : m - off] = diag
            else:
                data[r, -off:] = diag
        return Banded(offsets, data)

    def Omega1(self, domain: Hyperrectangle = None, return_log: bool = False, **context: torch.Tensor):
        if domain is not None:
            raise NotImplementedError("box integrals of B-splines are not implemented")
        if return_log:
            return torch.log(self._mass) + Basis._log_coeffs(self.coeffs(**context))
        return self._mass * Basis._coeff_tensor(self.coeffs(**context))

    def Omega2(
        self,
        other: "BSpline1DBasis",
        domain: Hyperrectangle = None,
        return_log: bool = False,
        **context: torch.Tensor,
    ) -> Banded | torch.Tensor:
        if self._cellwise or (isinstance(other, BSpline1DBasis) and other._cellwise):
            raise NotImplementedError("Omega2 requires non-cellwise open-uniform bases")
        if not isinstance(other, BSpline1DBasis):
            raise TypeError("other must be BSpline1DBasis")
        if self._n_cells != other._n_cells or self._degree != other._degree:
            raise ValueError("BSpline1DBasis Omega2 requires matching n_cells and degree")
        if self.batch_size() != other.batch_size():
            raise ValueError("batch sizes must match")
        if domain is None:
            geom = self._gram
        else:
            lo = torch.as_tensor(domain.low, dtype=self._knots.dtype, device=self._knots.device).reshape(-1)[0]
            hi = torch.as_tensor(domain.high, dtype=self._knots.dtype, device=self._knots.device).reshape(-1)[0]
            geom = self._pack_banded(self._cell_gram(lo, hi))
        data = geom.data.unsqueeze(0).expand(self._batch_size, -1, -1)
        banded = Banded(geom.offsets, data)
        if return_log:
            lc0 = Basis._log_coeffs(self.coeffs(**context))
            lc1 = Basis._log_coeffs(other.coeffs(**context))
            return torch.log(banded.to_dense()) + lc0[:, :, None] + lc1[:, None, :]
        return (
            banded
            .mul_diag_left(Basis._coeff_tensor(self.coeffs(**context)))
            .mul_diag_right(Basis._coeff_tensor(other.coeffs(**context)))
        )

    # ------------------------------------------------------------------
    # Cellwise conversion / algebra
    # ------------------------------------------------------------------

    @staticmethod
    def _bernstein_matrix(
        degree: int, *, dtype: torch.dtype, device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Interior interpolation nodes and Bernstein evaluation matrix."""
        p = degree
        if p == 0:
            u = torch.tensor([0.5], dtype=dtype, device=device)
        else:
            j = torch.arange(p + 1, dtype=dtype, device=device)
            u = 0.5 * (1.0 - torch.cos(torch.pi * (j + 0.5) / (p + 1)))
        i = torch.arange(p + 1, dtype=dtype, device=device)
        comb = torch.tensor([math.comb(p, k) for k in range(p + 1)], dtype=dtype, device=device)
        B = comb[None, :] * u[:, None] ** i[None, :] * (1.0 - u[:, None]) ** (p - i)[None, :]
        return u, B

    def _cell_coeffs(self) -> torch.Tensor:
        """Return coefficients as ``(batch, n_cells, degree+1)``."""
        c = Basis._coeff_tensor(self.coeffs())
        if c.ndim == 1:
            c = c.unsqueeze(0)
        if self._cellwise:
            return c.reshape(c.shape[0], self._n_cells, self._degree + 1)

        p = self._degree
        dtype, device = self.dtype_device()
        u, E = self._bernstein_matrix(p, dtype=dtype, device=device)
        h = 1.0 / self._n_cells
        x = self._breaks[:-1, None] + h * u[None, :]
        B = self.eval_basis(x.reshape(-1), self._knots, p, self._n_basis).reshape(
            self._n_cells, p + 1, self._n_basis
        )
        values = torch.einsum("bi,cji->bcj", c, B)
        return torch.linalg.solve(E, values.transpose(-1, -2)).transpose(-1, -2)

    @classmethod
    def _from_cells(cls, coeffs: torch.Tensor, n_cells: int, degree: int) -> "BSpline1DBasis":
        """Construct an exact cellwise basis from (..., cells, degree+1)."""
        coeffs = coeffs.flatten(-2)
        return cls(
            n_cells=n_cells, degree=degree, batch_size=coeffs.shape[0],
            coeffs=FixedParameters(coeffs), dtype=coeffs.dtype, device=coeffs.device, cellwise=True,
        )

    def shift_cells(self, shift: int) -> "BSpline1DBasis":
        """Return ``g(x) = f(x + shift / n_cells)``. Values shifted outside [0,1] are zero."""
        shift = int(shift)
        c = self._cell_coeffs()
        n = self._n_cells
        if abs(shift) >= n:
            out = torch.zeros_like(c)
        elif shift > 0:
            out = torch.cat((c[:, shift:], c.new_zeros(c.shape[0], shift, c.shape[-1])), dim=1)
        elif shift < 0:
            s = -shift
            out = torch.cat((c.new_zeros(c.shape[0], s, c.shape[-1]), c[:, : n - s]), dim=1)
        else:
            out = c
        return self._from_cells(out, n, self._degree)

    def product(self, other: "BSpline1DBasis") -> "BSpline1DBasis":
        """Exact pointwise product using FFT Bernstein convolution."""
        if not isinstance(other, BSpline1DBasis):
            raise TypeError("other must be BSpline1DBasis")
        if self._n_cells != other._n_cells:
            raise ValueError("product requires matching n_cells")
        a, b = self._cell_coeffs(), other._cell_coeffs()
        ba, bb = a.shape[0], b.shape[0]
        if ba != bb and ba != 1 and bb != 1:
            raise ValueError(f"incompatible batch sizes {ba} and {bb}")
        p, q = self._degree, other._degree
        r = p + q
        dtype, device = a.dtype, a.device
        cp = torch.tensor([math.comb(p, i) for i in range(p + 1)], dtype=dtype, device=device)
        cq = torch.tensor([math.comb(q, i) for i in range(q + 1)], dtype=dtype, device=device)
        cr = torch.tensor([math.comb(r, i) for i in range(r + 1)], dtype=dtype, device=device)
        a, b = a * cp, b * cq
        n_out = r + 1
        n_fft = 1 << (n_out - 1).bit_length()
        work_dtype = torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype
        A = torch.fft.rfft(a.to(work_dtype), n=n_fft, dim=-1)
        B = torch.fft.rfft(b.to(work_dtype), n=n_fft, dim=-1)
        out = torch.fft.irfft(A * B, n=n_fft, dim=-1)[..., :n_out]
        return self._from_cells((out / cr.to(work_dtype)).to(dtype), self._n_cells, r)

@lru_cache(maxsize=32)
def _polynomial_quad(order: int):
    return leggauss(order)


class UnitBoxPolynomialBasis(SeparableBasis):
    """Fixed, per-coordinate polynomial features (the full Kronecker basis stays implicit)."""

    def __init__(self, dim: int, n_basis: int, batch_size: int = 1, *,
                 dtype: torch.dtype = torch.float32, device=None):
        if dim < 1 or n_basis < 1 or batch_size < 1:
            raise ValueError("dim, n_basis and batch_size must be positive")
        # SeparableBasis requires a parameter tensor; this is fixed bookkeeping only.
        fixed = torch.zeros(batch_size, dim, n_basis, dtype=dtype, device=device)
        super().__init__(params=(FixedParameters(fixed),), coeffs=None)

    def _bounds(self, domain: Hyperrectangle = None):
        dtype, device = self.dtype_device()
        dim = self.dim()
        if domain is None:
            lo = torch.zeros(dim, dtype=dtype, device=device)
            hi = torch.ones(dim, dtype=dtype, device=device)
            return lo, hi
        lo = torch.as_tensor(domain.low, dtype=dtype, device=device)
        hi = torch.as_tensor(domain.high, dtype=dtype, device=device)
        if lo.shape[-1] == 1 and dim > 1:
            lo = lo.expand(*lo.shape[:-1], dim)
            hi = hi.expand(*hi.shape[:-1], dim)
        if lo.shape[-1] != dim or hi.shape[-1] != dim:
            raise ValueError(
                f"domain bounds last dim must be {dim}, got "
                f"low={tuple(lo.shape)} high={tuple(hi.shape)}"
            )
        if bool(((lo < 0) | (hi > 1) | (lo > hi)).any()):
            raise ValueError("Expected 0 <= domain.low <= domain.high <= 1 in each dimension")
        return lo, hi

    def _quadrature(self, degree, domain: Hyperrectangle = None):
        lo, hi = self._bounds(domain)
        nodes, weights = _polynomial_quad(degree // 2 + 1)  # exact through 'degree'
        z = torch.as_tensor(nodes, dtype=lo.dtype, device=lo.device)
        w = torch.as_tensor(weights, dtype=lo.dtype, device=lo.device)
        # lo/hi: (dim,) or (batch, dim) → nodes/weights (k, dim) or (k, batch, dim)
        q_shape = (z.shape[0],) + (1,) * lo.ndim
        z_b = z.reshape(q_shape)
        w_b = w.reshape(q_shape)
        mid = (lo + hi) / 2
        half = (hi - lo) / 2
        return mid + half * z_b, w_b * half

    def _align_domain_batch(self, g: torch.Tensor, *, trailing: int) -> torch.Tensor:
        """Place quadrature result on leading batch axis ``(batch, dim, ...)``.

        Unbatched quadrature yields ``(dim, *trailing)``; expand over ``batch_size``.
        Domain-batched quadrature yields ``(B, dim, *trailing)``; require ``B`` to
        match ``batch_size`` unless the basis batch is 1.
        """
        bs = self.batch_size()
        if g.ndim == 1 + trailing:
            return g.unsqueeze(0).expand(bs, *((-1,) * g.ndim))
        if g.ndim != 2 + trailing:
            raise ValueError(
                f"expected rank {1 + trailing} or {2 + trailing}, got {g.ndim}"
            )
        B = g.shape[0]
        if bs == 1:
            return g
        if bs != B:
            raise ValueError(
                f"domain batch {B} must match basis batch {bs} "
                "(or basis batch must be 1)"
            )
        return g

    def gram_dim(self, other, domain: Hyperrectangle = None):
        """Real, signed 1D Gram matrices, shape (batch, dim, n_self, n_other)."""
        if type(self) is not type(other) or self.dim() != other.dim() or self.batch_size() != other.batch_size():
            raise ValueError("Gram requires the same basis type, dimension, and batch size")
        if domain is None:
            g = self._full_gram(other)
            return g.expand(self.batch_size(), self.dim(), -1, -1)
        degree = self.n_basis_functions() + other.n_basis_functions() - 2
        x, w = self._quadrature(degree, domain)
        a = self._eval_local(x)
        b = other._eval_local(x)
        if x.ndim == 2:
            g = torch.einsum('kdi,kdj,kd->dij', a, b, w)
        else:
            g = torch.einsum('kbdi,kbdj,kbd->bdij', a, b, w)
        return self._align_domain_batch(g, trailing=2)

    def _integrals_dim(self, domain: Hyperrectangle = None):
        if domain is None:
            return self._full_integrals().expand(self.batch_size(), self.dim(), -1)
        x, w = self._quadrature(self.n_basis_functions() - 1, domain)
        a = self._eval_local(x)
        if x.ndim == 2:
            g = torch.einsum('kdi,kd->di', a, w)
        else:
            g = torch.einsum('kbdi,kbd->bdi', a, w)
        return self._align_domain_batch(g, trailing=1)

    def eval_dim(self, y: torch.Tensor, **context : torch.Tensor):
        self._check_eval_batch(y)
        return self._eval_local(y)

    def forward(self, y: torch.Tensor, **context : torch.Tensor):
        out = self.eval_dim(y, **context).prod(dim=1)
        return out * self.coeffs(**context)

    @staticmethod
    def _maybe_log(values, return_log: bool):
        if not return_log:
            return values
        if bool((values < 0).any()):
            raise ValueError(
                "return_log=True is only defined when the per-dimension "
                "integrals are nonnegative (e.g. a NonnegativeBasis); "
                "signed bases such as ShiftedLegendreBasis must use "
                "return_log=False so negative values are preserved"
            )
        return torch.log(values)

    def _check_polynomial_other(self, other):
        if type(self) is not type(other) or self.dim() != other.dim() or self.batch_size() != other.batch_size():
            raise ValueError("Gram requires the same basis type, dimension, and batch size")

    def Omega1_dim(self, domain: Hyperrectangle = None, return_log: bool = False, **context):
        return self._maybe_log(self._integrals_dim(domain), return_log)

    def Omega2_dim(self, other, domain: Hyperrectangle = None, return_log: bool = False, **context):
        return self._maybe_log(self.gram_dim(other, domain), return_log)

    def Omega3_dim(self, other1, other2, domain: Hyperrectangle = None, return_log: bool = False, **context):
        self._check_polynomial_other(other1)
        self._check_polynomial_other(other2)
        degree = (
            (self.n_basis_functions() - 1)
            + (other1.n_basis_functions() - 1)
            + (other2.n_basis_functions() - 1)
        )
        x, w = self._quadrature(degree, domain)
        a = self._eval_local(x)
        b = other1._eval_local(x)
        c = other2._eval_local(x)
        if x.ndim == 2:
            g = torch.einsum('qdi,qdj,qdk,qd->dijk', a, b, c, w)
        else:
            g = torch.einsum('qbdi,qbdj,qbdk,qbd->bdijk', a, b, c, w)
        g = self._align_domain_batch(g, trailing=3)
        return self._maybe_log(g, return_log)

    def Omega22_dim(self, other, domain: Hyperrectangle = None, return_log: bool = False, **context):
        self._check_polynomial_other(other)
        degree = 2 * (self.n_basis_functions() - 1) + 2 * (other.n_basis_functions() - 1)
        x, w = self._quadrature(degree, domain)
        a = self._eval_local(x)
        b = other._eval_local(x)
        if x.ndim == 2:
            g = torch.einsum('qdi,qdj,qdk,qdl,qd->dijkl', a, a, b, b, w)
        else:
            g = torch.einsum('qbdi,qbdj,qbdk,qbdl,qbd->bdijkl', a, a, b, b, w)
        g = self._align_domain_batch(g, trailing=4)
        return self._maybe_log(g, return_log)


class ShiftedLegendreBasis(UnitBoxPolynomialBasis):
    """Orthonormal shifted Legendre polynomials sqrt(2j+1) P_j(2x-1)."""

    def __init__(self, dim: int, n_basis: int, batch_size: int = 1, **kwargs):
        super().__init__(dim, n_basis, batch_size, **kwargs)
        dtype, device = self.dtype_device()
        self._scales = (2 * torch.arange(n_basis, dtype=dtype, device=device) + 1).sqrt()

    def _eval_local(self, y):
        z = 2 * y - 1
        polys = [torch.ones_like(z)]
        if self.n_basis_functions() > 1:
            polys.append(z)
        for j in range(1, self.n_basis_functions() - 1):
            polys.append(((2*j + 1)*z*polys[-1] - j*polys[-2]) / (j + 1))
        out = torch.stack(polys, dim=-1)
        return out * self._scales.to(dtype=y.dtype, device=y.device)

    def _full_gram(self, other):
        a = torch.arange(self.n_basis_functions(), device=self.dtype_device()[1])
        b = torch.arange(other.n_basis_functions(), device=a.device)
        return (a[:, None] == b[None, :]).to(self.dtype_device()[0])[None, None]

    def _full_integrals(self):
        dtype, device = self.dtype_device()
        return torch.nn.functional.one_hot(torch.tensor(0, device=device), self.n_basis_functions()).to(dtype)[None, None]


class BernsteinBasis(UnitBoxPolynomialBasis, NonnegativeBasis):
    """Degree-(n_basis-1) Bernstein polynomials on [0, 1]."""

    def __init__(self, dim: int, n_basis: int, batch_size: int = 1, **kwargs):
        super().__init__(dim, n_basis, batch_size, **kwargs)
        dtype, device = self.dtype_device()
        self._binom = torch.tensor([math.comb(n_basis - 1, j) for j in range(n_basis)],
                                   dtype=dtype, device=device)

    def _eval_local(self, y):
        p = self.n_basis_functions() - 1
        j = torch.arange(p + 1, dtype=y.dtype, device=y.device)
        x = y.unsqueeze(-1)
        return self._binom.to(dtype=y.dtype, device=y.device) * x.pow(j) * (1 - x).pow(p - j)

    def _full_gram(self, other):
        return self._full_log_gram(other).exp()[None, None]

    def _full_log_gram(self, other):
        dtype, device = self.dtype_device()
        p, q = self.n_basis_functions() - 1, other.n_basis_functions() - 1
        i = torch.arange(p + 1, dtype=dtype, device=device)[:, None]
        j = torch.arange(q + 1, dtype=dtype, device=device)[None, :]
        logbinom = lambda n, k: math.lgamma(n + 1) - torch.lgamma(k + 1) - torch.lgamma(n - k + 1)
        return logbinom(p, i) + logbinom(q, j) - logbinom(p + q, i + j) - math.log(p + q + 1)

    def _full_integrals(self):
        dtype, device = self.dtype_device()
        return torch.full((1, 1, self.n_basis_functions()), 1 / self.n_basis_functions(),
                          dtype=dtype, device=device)

    def Omega2_dim(self, other, domain: Hyperrectangle = None, return_log: bool = False, **context):
        if domain is None:
            # Analytic log-gram avoids an exp/log round-trip on the full box.
            self._check_polynomial_other(other)
            log_g = self._full_log_gram(other)[None, None].expand(self.batch_size(), self.dim(), -1, -1)
            return log_g if return_log else torch.exp(log_g)
        return super().Omega2_dim(other, domain, return_log=return_log, **context)
