"""Analytically normalized linear factor forms for Bayesian filtering.

All coefficient providers use a leading singleton batch dimension.  The
transition and observation matrices are stored as nonnegative stochastic
weights; their effective coefficients are computed from exact basis integrals.
"""

import torch

from .basis_functions import Basis
from .density_model import DensityModel, MarkovTransitionModel, ObservationModel
from .parameters import FixedParameters, Parameters
from rational_factor.tools.set import Hyperrectangle


class _LogFixedParameters(FixedParameters):
    """Fixed positive parameters stored in log space to avoid exp overflow/underflow."""

    def __call__(self, **context):
        return self._p.exp()

    def log_forward(self, **context) -> torch.Tensor:
        return self._p


def _vector(provider):
    value = Basis._coeff_tensor(provider())
    if value.ndim == 2 and value.shape[0] == 1:
        return value[0]
    if value.ndim == 1:
        return value
    raise ValueError("filter factor forms require singleton-batch coefficients")


def _log_vector(provider) -> torch.Tensor:
    if hasattr(provider, "log_forward"):
        value = provider.log_forward()
        if value.ndim == 2 and value.shape[0] == 1:
            return value[0]
        if value.ndim == 1:
            return value
        raise ValueError("filter factor forms require singleton-batch coefficients")
    return _log(_vector(provider))


def _matrix(provider):
    value = provider()
    if hasattr(value, "to_dense"):
        value = value.to_dense()
    if value.ndim == 3 and value.shape[0] == 1:
        return value[0]
    if value.ndim == 2:
        return value
    raise ValueError("filter factor forms require singleton-batch matrices")


def _omega3(first, second, third, domain=None, return_log: bool = False):
    value = first.Omega3(second, third, domain=domain, return_log=return_log)
    if value.shape[0] == 1:
        return value[0]
    raise ValueError("filter factor forms require singleton-batch bases")


def _log(value: torch.Tensor) -> torch.Tensor:
    return value.clamp_min(torch.finfo(value.dtype).tiny).log()


def _log_linear(basis: Basis, x: torch.Tensor, log_weights: torch.Tensor) -> torch.Tensor:
    return torch.logsumexp(basis.log_forward(x) + log_weights[None, :], dim=-1)


def _modules(bases, providers):
    basis_modules, coefficient_modules = Basis.get_deduplicated_module_list(bases)
    seen = {id(m) for m in (*basis_modules, *coefficient_modules)}
    coefficient_modules = list(coefficient_modules)
    for provider in providers:
        for module in provider.parameter_modules():
            if id(module) not in seen:
                coefficient_modules.append(module)
                seen.add(id(module))
    return torch.nn.ModuleList(basis_modules), torch.nn.ModuleList(coefficient_modules)


def _check_vector(name, provider, basis):
    if not isinstance(provider, Parameters):
        raise TypeError(f"{name} must be a Parameters provider")
    if _log_vector(provider).numel() != basis.n_basis_functions():
        raise ValueError(f"{name} must have {basis.n_basis_functions()} coefficients")


class Linear2FF(DensityModel):
    """p(x) = Z (s·xi(x)) (a·phi(x)) (c·psi(x))."""

    def __init__(self, d: Parameters, xi: Basis, a: Parameters, phi: Basis,
                 c: Parameters, psi: Basis, numerical_tolerance: float = 1e-20,
                 renormalize_h: bool = True, register_modules: bool = True):
        if not (xi.dim() == phi.dim() == psi.dim()):
            raise ValueError("xi, phi, and psi must have the same dimension")
        for name, provider, basis in (("d", d, xi), ("a", a, phi), ("c", c, psi)):
            _check_vector(name, provider, basis)
        super().__init__(phi.dim())
        self.d, self.xi, self.a, self.phi, self.c, self.psi = d, xi, a, phi, c, psi
        self.numerical_tolerance = numerical_tolerance
        self.renormalize_h = renormalize_h
        if register_modules:
            self._basis_modules, self._weight_modules = _modules((xi, phi, psi), (d, a, c))

    @classmethod
    def from_r2ff(cls, transition, psi, c, **kwargs):
        return cls(transition.d, transition.xi, transition.a, transition.phi,
                   c, psi, numerical_tolerance=transition.numerical_tolerance, **kwargs)

    def dtype_device(self):
        return self.phi.dtype_device()

    def basis_params(self):
        return self._basis_modules.parameters()

    def weight_params(self):
        return self._weight_modules.parameters()

    def log_mass(self, domain: Hyperrectangle = None):
        return torch.logsumexp(
            _omega3(self.xi, self.phi, self.psi, domain, return_log=True)
            + _log_vector(self.d)[:, None, None]
            + _log_vector(self.a)[None, :, None]
            + _log_vector(self.c)[None, None, :],
            dim=(0, 1, 2),
        )

    def mass(self, domain: Hyperrectangle = None):
        return self.log_mass(domain).exp()

    def norm_constant(self, log=False):
        log_z = -self.log_mass()
        return log_z if log else log_z.exp()

    def log_density(self, x: torch.Tensor):
        if x.ndim != 2 or x.shape[1] != self.features:
            raise ValueError("x must have shape (n_data, features)")
        result = (
            _log_linear(self.xi, x, _log_vector(self.d))
            + _log_linear(self.phi, x, _log_vector(self.a))
            + _log_linear(self.psi, x, _log_vector(self.c))
        )
        if self.renormalize_h:
            result = result + self.norm_constant(log=True)
        return result

    def integrate(self, region: Hyperrectangle):
        if self.renormalize_h:
            return (self.log_mass(domain=region) - self.log_mass()).exp()
        return self.mass(domain=region)


class LinearR2FF(MarkovTransitionModel):
    """p(x'|x) = r(x') g(x') f(x,x') / g(x).

    With t_j = integral r(x') g(x') psi_j(x') dx', the effective
    f matrix is Q_ij = a_i B_ij / t_j.  Rows of B sum to one, so
    sum_j Q_ij t_j = a_i and the density integrates to one for every x.
    """

    def __init__(self, d: Parameters, xi: Basis, a: Parameters, phi: Basis,
                 psi: Basis, B: Parameters, numerical_tolerance: float = 1e-20,
                 register_modules: bool = True):
        if not (xi.dim() == phi.dim() == psi.dim()):
            raise ValueError("xi, phi, and psi must have the same dimension")
        _check_vector("d", d, xi)
        _check_vector("a", a, phi)
        if not isinstance(B, Parameters):
            raise TypeError("B must be a Parameters provider")
        if _matrix(B).shape != (phi.n_basis_functions(), psi.n_basis_functions()):
            raise ValueError("B shape must match phi and psi basis counts")
        super().__init__(phi.dim())
        self.d, self.xi, self.a, self.phi, self.psi, self.B = d, xi, a, phi, psi, B
        self.numerical_tolerance = numerical_tolerance
        if register_modules:
            self._basis_modules, self._weight_modules = _modules((phi, psi), (a, B))

    @classmethod
    def from_rf(cls, observation, a, phi, psi, B, **kwargs):
        return cls(observation.d, observation.xi, a, phi, psi, B, **kwargs)

    def dtype_device(self):
        return self.phi.dtype_device()

    def basis_params(self):
        return self._basis_modules.parameters()

    def weight_params(self):
        return self._weight_modules.parameters()

    def _log_B(self):
        log_B = _log(_matrix(self.B))
        return log_B - torch.logsumexp(log_B, dim=-1, keepdim=True)

    def log_moment(self):
        return torch.logsumexp(
            _omega3(self.xi, self.phi, self.psi, return_log=True)
            + _log_vector(self.d)[:, None, None]
            + _log_vector(self.a)[None, :, None],
            dim=(0, 1),
        )

    def effective_matrix(self):
        return (_log_vector(self.a)[:, None] + self._log_B() - self.log_moment()[None, :]).exp()

    def log_density(self, xp: torch.Tensor, *, conditioner: torch.Tensor, **context):
        x = conditioner
        log_a = _log_vector(self.a)
        log_phi_x = self.phi.log_forward(x) + log_a[None, :]
        log_w = torch.logsumexp(log_phi_x[:, :, None] + self._log_B()[None, :, :], dim=1)
        log_f = torch.logsumexp(log_w - self.log_moment()[None, :] + self.psi.log_forward(xp), dim=-1)
        return (
            _log_linear(self.xi, xp, _log_vector(self.d))
            + _log_linear(self.phi, xp, log_a)
            + log_f
            - torch.logsumexp(log_phi_x, dim=-1)
        )

    def propagate(self, belief: Linear2FF) -> Linear2FF:
        if not isinstance(belief, Linear2FF):
            raise TypeError("LinearR2FF.propagate requires Linear2FF")
        if belief.phi is not self.phi or belief.a is not self.a:
            raise ValueError("belief g must share the transition's phi and a")
        log_source = torch.logsumexp(
            _omega3(belief.xi, self.phi, belief.psi, return_log=True)
            + _log_vector(belief.d)[:, None, None]
            + _log_vector(belief.c)[None, None, :],
            dim=(0, 2),
        )
        if belief.renormalize_h:
            log_source = log_source + belief.norm_constant(log=True)
        log_cp = torch.logsumexp(
            _log_vector(self.a)[:, None] + self._log_B() + log_source[:, None],
            dim=0,
        ) - self.log_moment()
        return Linear2FF(self.d, self.xi, self.a, self.phi,
                         _LogFixedParameters(log_cp[None, :]), self.psi,
                         numerical_tolerance=self.numerical_tolerance,
                         renormalize_h=False, register_modules=False)


class LinearRF(ObservationModel):
    """p(o|x) = zeta(o)^T Lambda xi(x) / r(x), r(x)=d·xi(x)."""

    def __init__(self, d: Parameters, xi: Basis, zeta: Basis, E: Parameters,
                 numerical_tolerance: float = 1e-20, register_modules: bool = True):
        _check_vector("d", d, xi)
        if not isinstance(E, Parameters):
            raise TypeError("E must be a Parameters provider")
        if _matrix(E).shape != (xi.n_basis_functions(), zeta.n_basis_functions()):
            raise ValueError("E shape must be (n_xi, n_zeta)")
        super().__init__(zeta.dim(), xi.dim())
        self.d, self.xi, self.zeta, self.E = d, xi, zeta, E
        self.numerical_tolerance = numerical_tolerance
        if register_modules:
            self._basis_modules, self._weight_modules = _modules((xi, zeta), (d, E))

    def dtype_device(self):
        return self.xi.dtype_device()

    def basis_params(self):
        return self._basis_modules.parameters()

    def weight_params(self):
        return self._weight_modules.parameters()

    def _log_E(self):
        log_E = _log(_matrix(self.E))
        return log_E - torch.logsumexp(log_E, dim=-1, keepdim=True)

    def effective_matrix(self):
        log_omega = self.zeta.Omega1(return_log=True).reshape(-1)
        return (self._log_E() + _log_vector(self.d)[:, None] - log_omega[None, :]).T.exp()

    def log_density(self, o: torch.Tensor, *, conditioner: torch.Tensor, **context):
        log_d = _log_vector(self.d)
        log_omega = self.zeta.Omega1(return_log=True).reshape(-1)
        log_xi_x = self.xi.log_forward(conditioner) + log_d[None, :]
        log_w = torch.logsumexp(log_xi_x[:, :, None] + self._log_E()[None, :, :], dim=1)
        log_num = torch.logsumexp(log_w - log_omega[None, :] + self.zeta.log_forward(o), dim=-1)
        return log_num - torch.logsumexp(log_xi_x, dim=-1)

    def update(self, belief: Linear2FF, o: torch.Tensor, **context) -> Linear2FF:
        if not isinstance(belief, Linear2FF):
            raise TypeError("LinearRF.update requires Linear2FF")
        if belief.xi is not self.xi or belief.d is not self.d:
            raise ValueError("prior s must share the observation's xi and d")
        if o.ndim == 1:
            o = o[None, :]
        if o.shape != (1, self.features):
            raise ValueError("update expects one observation")
        log_omega = self.zeta.Omega1(return_log=True).reshape(-1)
        log_updated_d = torch.logsumexp(
            self._log_E() + _log_vector(self.d)[:, None] - log_omega[None, :] + self.zeta.log_forward(o)[0][None, :],
            dim=-1,
        )
        return Linear2FF(_LogFixedParameters(log_updated_d[None, :]), self.xi,
                         belief.a, belief.phi, belief.c, belief.psi,
                         numerical_tolerance=belief.numerical_tolerance,
                         renormalize_h=True, register_modules=False)
