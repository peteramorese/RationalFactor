import torch
import copy
import itertools
from .basis_functions import Basis, SeparableBasis, NonnegativeBasis, GaussianBasis
from .density_model import DensityModel, ConditionalDensityModel, MarkovTransitionModel
from .distributions import Gaussian
from .parameters import Parameters, FixedParameters, PSDMatrixParameters
from .structured_matrices import Matrix, DenseMatrix, as_matrix
from .structured_vectors import as_vector, Vector
from rational_factor.tools.set import Hyperrectangle


# Linear models #

class LinearRFF(MarkovTransitionModel):
    def __init__(self, a : Parameters, phi : Basis, psi : Basis, B : Parameters,
                numerical_tolerance : float = 1e-20, register_modules : bool = True):
        assert phi.dim() == psi.dim(), "phi and psi must have the same dimension"
        assert (callable(a) and hasattr(a, "is_trainable") and
                hasattr(a, "parameter_modules")), "a must be a Parameters-like object"
        assert isinstance(phi, Basis), "phi must be a Basis"
        assert isinstance(psi, Basis), "psi must be a Basis"
        a_vals = a()
        a_shape = tuple(a_vals.shape) if hasattr(a_vals, "shape") else tuple(a_vals.size())
        batch_size = phi.batch_size()
        n_basis = phi.n_basis_functions()
        a_ok = a_shape == (batch_size, n_basis) or (
            batch_size == 1 and a_shape == (n_basis,)
        )
        assert a_ok, (
            "a must have shape "
            f"({batch_size}, {n_basis})"
            + (f" or ({n_basis},)" if batch_size == 1 else "")
            + f", got {a_shape}"
        )
        super().__init__(phi.dim())

        self.a = a
        self.phi = phi
        self.psi = psi
        
        expected = (batch_size, n_basis, n_basis)
        expected_unbatched = (n_basis, n_basis)

        B_m = B()
        shape_ok = (
            B_m.shape == expected
            or (batch_size == 1 and B_m.shape == expected_unbatched)
        ) and hasattr(B_m, "matvec")
        assert shape_ok, (
            f"B() must be a Matrix of shape {expected}"
            + (f" or {expected_unbatched}" if batch_size == 1 else "")
            + f", got {type(B_m).__name__} {tuple(getattr(B_m, 'shape', ()))}"
        )

        self.B = B
        self.numerical_tolerance = numerical_tolerance
        self._supports_set_complement = True

        if register_modules:
            param_modules, coeff_modules = Basis.get_deduplicated_module_list([phi, psi])
            coeff_modules = list(coeff_modules)
            seen = {id(c) for c in coeff_modules}
            if getattr(a, "is_module", lambda: False)() and id(a) not in seen:
                coeff_modules.append(a)
                seen.add(id(a))
            for module in a.parameter_modules():
                if id(module) not in seen:
                    coeff_modules.append(module)
                    seen.add(id(module))
            self._param_modules = torch.nn.ModuleList(param_modules)
            self._coeff_modules = torch.nn.ModuleList(coeff_modules)
            matrix_modules = B.parameter_modules()
            self._matrix_param_modules = torch.nn.ModuleList(dict.fromkeys(matrix_modules))

    def dtype_device(self):
        return self.phi.dtype_device()

    def g_basis(self) -> Basis:
        """Return a Basis view of ``g = a * phi`` (phi shallow-copied with coeffs ``a``)."""
        g = copy.copy(self.phi)
        g.set_coeffs(self.a)
        return g

    def log_density(self, xp : torch.Tensor, *, conditioner : torch.Tensor, **context : torch.Tensor):
        # f(x, xp) = phi(x)^T Q psi(xp) with Q = diag(a) @ B @ diag(q)^{-1},
        # q = Omega2^T a.  Applied as elementwise scales around B.matvec.
        x = conditioner
        tol = self.numerical_tolerance

        a = as_vector(self.a(**context), numerical_tolerance=tol)
        phi_x = as_vector(self.phi(x, **context), numerical_tolerance=tol)
        phi_xp = as_vector(self.phi(xp, **context), numerical_tolerance=tol)
        psi_xp = as_vector(self.psi(xp, **context), numerical_tolerance=tol)

        B = self.B(**context)
        Omega2 = as_matrix(self.psi.Omega2(self.phi, **context))
        q = as_vector(Omega2.matvec(a), numerical_tolerance=tol)

        # Q @ psi = a * (B @ (psi / q))
        Q_psi_xp = a * B.matvec(psi_xp / q)
        g_x = (a * phi_x).sum().clamp_min(0)
        g_xp = (a * phi_xp).sum().clamp_min(0)
        f = as_vector(phi_x * Q_psi_xp).sum().clamp_min(0)
        eps = torch.finfo(g_x.dtype).tiny
        return (torch.log(g_xp * f + eps) - torch.log(g_x + eps)).reshape(-1)

    def _propagate_c(self, B: Matrix, Omega2_normalization: Matrix, Omega2_transition: Matrix, a: Vector, c: Vector) -> torch.Tensor:
        q = as_vector(Omega2_normalization.matvec(a), numerical_tolerance=self.numerical_tolerance)
        return B.rev_matvec(a * Omega2_transition.rev_matvec(c)) / q

    def propagate(self, belief: "LinearFF") -> "LinearFF":
        r"""Propagate a LinearFF for one Markov step using base vector/matrix APIs.

        Omega_current[i,j] = integral phi_i(x) belief.psi_j(x) dx
        q[k] = sum_i a[i] integral phi_i(x) psi_k(x) dx
        c_next = (B.T @ (a * (Omega_current @ (c/Z)))) / q

        No coefficient-bearing basis copies are needed. The first propagation
        naturally uses the initial psi0; subsequent calls use self.psi.
        The belief's g factor must coincide with the transition's a*phi.
        """
        if not isinstance(belief, LinearFF):
            raise TypeError(
                "LinearRFF.propagate expects a LinearFF belief, got "
                f"{type(belief).__name__}"
            )

        tol = self.numerical_tolerance
        a = as_vector(self.a(), numerical_tolerance=tol)
        B = as_matrix(self.B())
        # Apply Z only when the belief renormalizes; otherwise ``c`` already
        # carries the intended (possibly unnormalized) scale.
        c = as_vector(belief.c(), numerical_tolerance=tol)
        if belief.is_auto_normalized():
            c = belief.norm_constant() * c
        
        # Omega2 between RFF bases used for normalization
        Omega2_normalization = as_matrix(self.psi.Omega2(self.phi))

        # Omega2 between RFF input basis and belief basis for transition
        Omega2_transition = as_matrix(belief.psi.Omega2(self.phi))

        cp = self._propagate_c(B, Omega2_normalization, Omega2_transition, a, c)

        return LinearFF(self.a, self.phi, FixedParameters(cp.to_dense()), self.psi, numerical_tolerance=belief.numerical_tolerance,
            renormalize_h=False, register_modules=False)

    def propagate_set(self, belief: "LinearFF", set: Hyperrectangle) -> "LinearFF":
        if not isinstance(belief, LinearFF):
            raise TypeError(
                "LinearRFF.propagate_set expects a LinearFF belief, got "
                f"{type(belief).__name__}"
            )

        tol = self.numerical_tolerance
        a = as_vector(self.a(), numerical_tolerance=tol)
        B = as_matrix(self.B())
        c = as_vector(belief.c(), numerical_tolerance=tol)
        if belief.is_auto_normalized():
            c = belief.norm_constant() * c

        # Omega2 between RFF bases used for normalization
        Omega2_normalization = as_matrix(self.psi.Omega2(self.phi))

        # Omega2 restricted to the set
        Omega2_set_transition = as_matrix(belief.psi.Omega2(self.phi, domain=set))

        set_prop_cp = self._propagate_c(B, Omega2_normalization, Omega2_set_transition, a, c)
        cp = set_prop_cp.to_dense().sum(dim=0)

        return LinearFF(self.a, self.phi, FixedParameters(cp), self.psi, numerical_tolerance=belief.numerical_tolerance,
            renormalize_h=False, register_modules=False)

    def propagate_set_complement(self, belief: "LinearFF", set: Hyperrectangle) -> "LinearFF":
        if not isinstance(belief, LinearFF):
            raise TypeError(
                "LinearRFF.propagate_set_complement expects a LinearFF belief, got "
                f"{type(belief).__name__}"
            )

        full_prop = self.propagate(belief)
        set_prop = self.propagate_set(belief, set)
        cp = full_prop.c() - set_prop.c()

        return LinearFF(self.a, self.phi, FixedParameters(cp), self.psi, numerical_tolerance=belief.numerical_tolerance,
            renormalize_h=False, register_modules=False)


class BeliefConditionedRFF(LinearRFF):
    r"""Linear RFF with its input reference density supplied by a ``LinearFF``.

    For ``belief(x) = g_in(x) h(x)``, with ``g_in = a_in.T @ phi_in``, use

        K(y | x, belief) = g_out(y) / g_in(x) * phi_in(x).T @ Q @ psi(y)
        g_out(y) = a.T @ phi(y)

    The nonnegative matrix provider ``B`` supplies *unnormalized* mixing rows.
    With ``m_j = integral g_out(y) psi_j(y) dy`` and ``s_i = sum_j B_ij``, set

        Q_ij = a_in[i] * B_ij / (s_i * m_j).

    Therefore ``Q @ m = a_in`` and each conditional is normalized. Both the
    input reference density and input basis come from the supplied belief,
    while ``a`` and ``phi`` belong exclusively to the output reference density.
    ``B`` must have shape (n_output_reference_bases, n_output_psi_bases), and
    each incoming belief must have the same number of input reference bases.
    These bases may have entirely different parameters from the output bases.
    """

    def __init__(self, a: Parameters, phi: Basis, psi: Basis, B: Parameters,
                 numerical_tolerance: float = 1e-20, register_modules: bool = True):
        if not isinstance(phi, NonnegativeBasis) or not isinstance(psi, NonnegativeBasis):
            raise TypeError("phi and psi must be nonnegative bases")
        if phi.dim() != psi.dim():
            raise ValueError("phi and psi must have the same dimension")
        if not (callable(a) and hasattr(a, "parameter_modules")):
            raise TypeError("a must be a Parameters-like provider")
        if not (callable(B) and hasattr(B, "parameter_modules")):
            raise TypeError("B must be a Parameters-like matrix provider")

        a_shape = tuple(a().shape)
        n_g = phi.n_basis_functions()
        n_psi = psi.n_basis_functions()
        batch = phi.batch_size()
        if psi.batch_size() != batch:
            raise ValueError("phi and psi must have the same parameter batch size")
        if a_shape not in ((batch, n_g), (n_g,) if batch == 1 else ()):
            raise ValueError(f"a has shape {a_shape}; expected ({batch}, {n_g})")
        B_value = as_matrix(B())
        B_shape = tuple(B_value.shape)
        if B_shape not in ((batch, n_g, n_psi), (n_g, n_psi) if batch == 1 else ()):
            raise ValueError(
                f"B has shape {B_shape}; expected ({batch}, {n_g}, {n_psi})"
            )

        # Do not use LinearRFF.__init__: it requires an input basis at
        # construction time and assumes a square transition matrix.
        MarkovTransitionModel.__init__(self, phi.dim())
        self.a, self.phi, self.psi, self.B = a, phi, psi, B
        self.numerical_tolerance = numerical_tolerance
        self._supports_set_complement = True

        if register_modules:
            param_modules, coeff_modules = Basis.get_deduplicated_module_list([phi, psi])
            coeff_modules = list(coeff_modules)
            seen = {id(module) for module in coeff_modules}
            if getattr(a, "is_module", lambda: False)() and id(a) not in seen:
                coeff_modules.append(a)
                seen.add(id(a))
            for module in a.parameter_modules():
                if id(module) not in seen:
                    coeff_modules.append(module)
                    seen.add(id(module))
            self._param_modules = torch.nn.ModuleList(param_modules)
            self._coeff_modules = torch.nn.ModuleList(coeff_modules)
            self._matrix_param_modules = torch.nn.ModuleList(
                dict.fromkeys(B.parameter_modules())
            )

    def _normalized_factors(self, belief: "LinearFF", **context):
        if not isinstance(belief, LinearFF):
            raise TypeError(
                "BeliefConditionedRFF requires a LinearFF belief, got "
                f"{type(belief).__name__}"
            )
        if belief.phi.dim() != self.features or belief.psi.dim() != self.features:
            raise ValueError("belief and transition dimensions must match")
        if not isinstance(belief.phi, NonnegativeBasis):
            raise TypeError("the input reference basis must be nonnegative")
        if belief.phi.n_basis_functions() != self.phi.n_basis_functions():
            raise ValueError(
                "the incoming belief's g basis must have "
                f"{self.phi.n_basis_functions()} components to match B"
            )
        if belief.phi.batch_size() != self.phi.batch_size():
            raise ValueError("belief and transition parameter batches must match")

        a_in = as_vector(belief.a(), numerical_tolerance=self.numerical_tolerance)
        a_out = as_vector(self.a(**context), numerical_tolerance=self.numerical_tolerance)
        B = as_matrix(self.B(**context))
        if bool((B.to_dense() < 0).any()):
            raise ValueError("B must be nonnegative; use a positive or stochastic matrix provider")
        if bool((a_in.to_dense() < 0).any()) or bool((a_out.to_dense() < 0).any()):
            raise ValueError("both input and output a coefficients must be nonnegative")

        q = as_vector(
            as_matrix(self.psi.Omega2(self.phi, **context)).matvec(a_out),
            numerical_tolerance=self.numerical_tolerance,
        )
        row_sum = as_vector(
            B.matvec(torch.ones(
                B.shape[-1], dtype=B.dtype, device=B.device
            )), numerical_tolerance=self.numerical_tolerance,
        )
        if bool((q.to_dense() <= 0).any()):
            raise ValueError("every output basis must have positive overlap with g_out")
        if bool((row_sum.to_dense() <= 0).any()):
            raise ValueError("every row of B must have positive total mass")
        # Dividing by row_sum permits any nonnegative B, not only row-stochastic B.
        # For a row-stochastic B this is the usual LinearRFF normalization.
        # These denominators were checked to be positive, so divide exactly;
        # adding numerical_tolerance would break normalization for tiny overlaps.
        a_scaled = a_in.to_dense() / row_sum.to_dense()
        return a_in, a_out, B, q, a_scaled

    def forward(self, xp: torch.Tensor, *, conditioner: torch.Tensor,
                belief: "LinearFF", **context: torch.Tensor):
        # ConditionalDensityModel.forward assumes every context has a .shape;
        # the belief is a DensityModel, so validate it separately.
        if (xp.ndim != 2 or conditioner.ndim != 2
                or xp.shape != conditioner.shape or xp.shape[1] != self.features):
            raise ValueError("xp and conditioner must have matching shape (n_data, features)")
        for name, value in context.items():
            if value.shape[0] != xp.shape[0]:
                raise ValueError(f"context {name!r} must match n_data")
        return torch.exp(self.log_density(xp, conditioner=conditioner, belief=belief, **context))

    def log_density(self, xp: torch.Tensor, *, conditioner: torch.Tensor,
                    belief: "LinearFF", **context: torch.Tensor):
        a_in, a_out, B, q, a_scaled = self._normalized_factors(belief, **context)
        x = conditioner
        tol = self.numerical_tolerance
        phi_x = as_vector(belief.phi(x), numerical_tolerance=tol)
        psi_xp = as_vector(self.psi(xp, **context), numerical_tolerance=tol)
        phi_xp = (
            psi_xp if self.phi is self.psi
            else as_vector(self.phi(xp, **context), numerical_tolerance=tol)
        )
        g_in = (a_in * phi_x).sum().clamp_min(0)
        g_out = (a_out * phi_xp).sum().clamp_min(0)
        f = (phi_x * (a_scaled * B.matvec(psi_xp.to_dense() / q.to_dense()))).sum().clamp_min(0)
        eps = torch.finfo(g_in.dtype).tiny
        return (torch.log(g_out + eps) + torch.log(f + eps) - torch.log(g_in + eps)).reshape(-1)

    def _propagate_conditioned(self, belief: "LinearFF", domain: Hyperrectangle = None,
                               **context: torch.Tensor):
        _, _, B, q, a_scaled = self._normalized_factors(belief, **context)
        tol = self.numerical_tolerance
        c = as_vector(belief.c(), numerical_tolerance=tol)
        if belief.is_auto_normalized():
            c = belief.norm_constant() * c

        gram = as_matrix(belief.psi.Omega2(belief.phi, domain=domain))
        input_overlap = gram.rev_matvec(c)
        cp = as_vector(B.rev_matvec(a_scaled * input_overlap),
                       numerical_tolerance=tol).to_dense() / q.to_dense()
        return cp

    def _output_belief(self, belief: "LinearFF", cp: torch.Tensor) -> "LinearFF":
        return LinearFF(
            self.a, self.phi, FixedParameters(cp), self.psi,
            numerical_tolerance=belief.numerical_tolerance,
            renormalize_h=False, register_modules=False,
        )

    def propagate(self, belief: "LinearFF") -> "LinearFF":
        return self._output_belief(belief, self._propagate_conditioned(belief))

    def propagate_set(self, belief: "LinearFF", set: Hyperrectangle) -> "LinearFF":
        cp = self._propagate_conditioned(belief, domain=set)
        # Batched boxes represent a union (or an additive sum if they overlap),
        # following LinearRFF.propagate_set's existing convention.
        if torch.as_tensor(set.low).ndim == 2:
            # A batch of boxes replaces the basis's singleton batch axis.
            # Restore that axis after summing contributions from all boxes.
            cp = cp.sum(dim=0, keepdim=True)
        return self._output_belief(belief, cp)

    def propagate_set_complement(self, belief: "LinearFF", set: Hyperrectangle) -> "LinearFF":
        cp = self._propagate_conditioned(belief) - self.propagate_set(belief, set).c()
        return self._output_belief(belief, cp)


class GaussianResidualLRFF(LinearRFF):
    r"""Correlated Gaussian transport plus a normalized residual linear RFF.

    phi and psi must be full-covariance GaussianBasis instances. The joint
    Gaussian over [x,y] is defined by q_mean (batch, 2*d) and q_cov, a
    PSDMatrixParameters provider of a (batch, 2*d, 2*d) covariance.

    The certified scale tau ensures that each residual input function
        u_i(x) = a_i [phi_i(x) - tau * eta_i(x)]
    is nonnegative, where eta_i(x) = integral q(x,y) phi_i(y) dy.
    Propagation preserves full-space Gaussian-mixture closure but does not
    support exclusion of an obstacle region.
    """

    def __init__(self, a: Parameters, phi: GaussianBasis, psi: GaussianBasis,
                 B: Parameters, q_mean: Parameters, q_cov: PSDMatrixParameters,
                 numerical_tolerance: float = 1e-20,
                 register_modules: bool = True, tau_fraction: float = 0.9):
        if not isinstance(phi, GaussianBasis) or not isinstance(psi, GaussianBasis):
            raise TypeError("phi and psi must be full-covariance GaussianBasis instances")
        if not isinstance(q_cov, PSDMatrixParameters):
            raise TypeError("q_cov must be a PSDMatrixParameters provider")
        if not isinstance(q_mean, Parameters):
            raise TypeError("q_mean must be a Parameters provider")
        if not 0.0 <= tau_fraction <= 1.0:
            raise ValueError("tau_fraction must lie in [0, 1]")

        super().__init__(a, phi, psi, B, numerical_tolerance=numerical_tolerance,
                         register_modules=register_modules)
        self._supports_set_complement = False
        self.q_mean = q_mean
        self.q_cov = q_cov
        self.tau_fraction = tau_fraction
        self._joint_parameters()  # Validate shapes at construction.

        if register_modules:
            seen = {id(mod) for group in (self._param_modules,
                                           self._coeff_modules,
                                           self._matrix_param_modules)
                    for mod in group}
            extra = []
            for provider in (q_mean, q_cov):
                for mod in provider.parameter_modules():
                    if id(mod) not in seen:
                        extra.append(mod)
                        seen.add(id(mod))
            self._joint_param_modules = torch.nn.ModuleList(extra)

    def _joint_parameters(self, **context: torch.Tensor):
        """Return the joint [x,y] mean/covariance without detaching gradients."""
        mean = self.q_mean(**context)
        cov = self.q_cov(**context).to_dense()
        if mean.ndim == 1:
            mean = mean.unsqueeze(0)
        if cov.ndim == 2:
            cov = cov.unsqueeze(0)
        d = self.phi.dim()
        if mean.ndim != 2 or mean.shape[-1] != 2*d:
            raise ValueError(f"q_mean() must have shape (batch, {2*d})")
        if cov.ndim != 3 or cov.shape[-2:] != (2*d, 2*d):
            raise ValueError(f"q_cov() must have shape (batch, {2*d}, {2*d})")
        batch = torch.broadcast_shapes(mean.shape[:1], cov.shape[:1],
                                       (self.phi.batch_size(),))[0]
        return mean.expand(batch, -1), cov.expand(batch, -1, -1)

    def _joint(self, **context: torch.Tensor) -> Gaussian:
        mean, cov = self._joint_parameters(**context)
        return Gaussian(mean, cov, batch_shape=(mean.shape[0],))

    def _normalization(self, **context: torch.Tensor):
        eta = self.phi.propagate_through(self._joint(**context), **context)
        bounds = self.phi.domination_bounds(eta, **context)
        tau = self.tau_fraction * bounds.min(dim=-1).values  # shape (batch,)
        a = Basis._coeff_tensor(self.a(**context))
        if a.ndim == 1:
            a = a.unsqueeze(0)
        # beta_j = <psi_j, a^T phi>; each basis includes its own coeffs.
        beta = torch.matmul(self.psi.Omega2(self.phi, **context).to_dense(),
                            a.unsqueeze(-1)).squeeze(-1)
        if torch.any(beta <= 0):
            raise ValueError("normalization beta must be strictly positive")
        if bool((a < 0).any()):
            raise ValueError("a must be nonnegative for a positive Markov kernel")
        phi_coeffs = Basis._coeff_tensor(self.phi.coeffs(**context))
        psi_coeffs = Basis._coeff_tensor(self.psi.coeffs(**context))
        if bool((phi_coeffs < 0).any()) or bool((psi_coeffs < 0).any()):
            raise ValueError("Gaussian basis coefficients must be nonnegative")
        B = as_matrix(self.B(**context)).to_dense()
        atol = 1e-5 if B.dtype in (torch.float16, torch.float32, torch.bfloat16) else 1e-10
        if bool((B < -atol).any()) or not bool(torch.allclose(
                B.sum(-1), torch.ones_like(B.sum(-1)), rtol=0, atol=atol)):
            raise ValueError("B must be nonnegative and row-stochastic")
        return eta, tau, beta, a

    def domination_bounds(self, **context: torch.Tensor) -> torch.Tensor:
        """Exact per-component ratios inf_x phi_i(x)/eta_i(x)."""
        eta = self.phi.propagate_through(self._joint(**context), **context)
        return self.phi.domination_bounds(eta, **context)

    def get_tau(self, **context: torch.Tensor) -> torch.Tensor:
        """Maximum certified joint-Gaussian scale times tau_fraction, per batch."""
        return self.tau_fraction * self.domination_bounds(**context).min(dim=-1).values

    def log_density(self, xp: torch.Tensor, *, conditioner: torch.Tensor,
                    **context: torch.Tensor):
        eta, tau, beta, a = self._normalization(**context)
        x = conditioner
        phi_x = self.phi(x, **context)
        phi_y = self.phi(xp, **context)
        psi_y = self.psi(xp, **context)
        u_x = a * (phi_x - tau[..., None] * eta(x, **context))
        B = as_matrix(self.B(**context)).to_dense()
        basis_out = torch.matmul(B, (psi_y / beta).unsqueeze(-1)).squeeze(-1)
        residual = (u_x * basis_out).sum(-1)
        mean, cov = self._joint_parameters(**context)
        joint_log = torch.distributions.MultivariateNormal(
            mean, covariance_matrix=cov).log_prob(torch.cat((x, xp), dim=-1))
        interaction = tau * torch.exp(joint_log) + residual
        gx = (a * phi_x).sum(-1)
        gy = (a * phi_y).sum(-1)
        tiny = torch.finfo(gx.dtype).tiny
        return (torch.log(gy.clamp_min(tiny))
                + torch.log(interaction.clamp_min(tiny))
                - torch.log(gx.clamp_min(tiny))).reshape(-1)

    def propagate(self, belief: "LinearFF") -> "LinearFF":
        """Exact full-space propagation; h gains a fixed number of Gaussians.

        The belief must share the identical a, phi parameters with this model,
        so that the rational denominator cancels algebraically.
        """
        if not isinstance(belief, LinearFF):
            raise TypeError("GaussianResidualLRFF.propagate requires a LinearFF")
        if belief.a is not self.a or belief.phi is not self.phi:
            raise ValueError("belief must share a and phi with this transition")
        if not isinstance(belief.psi, GaussianBasis):
            raise TypeError("the belief's h basis must be GaussianBasis")
        eta, tau, beta, a = self._normalization()
        c = Basis._coeff_tensor(belief.c())
        if c.ndim == 1:
            c = c.unsqueeze(0)
        if belief.is_auto_normalized():
            c = belief.norm_constant() * c

        # Residual: integral u_i(x) h(x) dx = a_i * (<phi_i,h> - tau*<eta_i,h>).
        overlap_phi = self.phi.Omega2(belief.psi).to_dense()
        overlap_eta = eta.Omega2(belief.psi).to_dense()
        weights = a * (
            torch.matmul(overlap_phi, c.unsqueeze(-1)).squeeze(-1)
            - tau[..., None] * torch.matmul(overlap_eta, c.unsqueeze(-1)).squeeze(-1)
        )
        B = as_matrix(self.B()).to_dense()
        c_residual = torch.matmul(B.transpose(-1, -2),
                                  weights.unsqueeze(-1)).squeeze(-1) / beta

        # Gaussian transport: swap joint [x,y] to [y,x], since propagate_through
        # integrates over its SECOND argument. Each input h Gaussian generates
        # exactly one full Gaussian in the output with no component explosion.
        mean, cov = self._joint_parameters()
        d = self.phi.dim()
        index = torch.cat((torch.arange(d, 2*d, device=mean.device),
                           torch.arange(d, device=mean.device)))
        swapped = Gaussian(mean.index_select(-1, index),
                           cov.index_select(-2, index).index_select(-1, index),
                           batch_shape=(mean.shape[0],))
        transported = belief.psi.propagate_through(swapped)
        output_basis = self.psi
        m1, s1 = transported.means_covariances()
        m2, s2 = output_basis.means_covariances()
        new_mean = torch.cat((m1, m2), dim=1)
        new_cov = torch.cat((s1, s2), dim=1)
        new_amplitude = torch.cat((Basis._coeff_tensor(transported.coeffs()),
                                   Basis._coeff_tensor(output_basis.coeffs())), dim=-1)
        new_basis = GaussianBasis(
            FixedParameters(new_mean), FixedParameters(new_cov),
            FixedParameters(new_amplitude),
        )
        new_c = torch.cat((tau[..., None] * c, c_residual), dim=-1)
        return LinearFF(self.a, self.phi, FixedParameters(new_c), new_basis,
                        numerical_tolerance=belief.numerical_tolerance,
                        renormalize_h=False, register_modules=False)



class LinearFF(DensityModel):
    def __init__(self, a: Parameters, phi: Basis, c: Parameters, psi: Basis,
                 numerical_tolerance: float = 1e-20, renormalize_h: bool = True,
                 register_modules: bool = True):
        if not isinstance(phi, Basis) or not isinstance(psi, Basis):
            raise TypeError("phi and psi must be Basis instances")
        if phi.dim() != psi.dim():
            raise ValueError("phi and psi must have the same dimension")
        for name, provider, basis in (("a", a, phi), ("c", c, psi)):
            if not (callable(provider) and hasattr(provider, "is_trainable")
                    and hasattr(provider, "parameter_modules")):
                raise TypeError(f"{name} must be a Parameters-like provider")
            values = provider()
            actual = tuple(values.shape)
            expected = (basis.batch_size(), basis.n_basis_functions())
            if actual != expected and not (basis.batch_size() == 1 and
                                           actual == (basis.n_basis_functions(),)):
                raise ValueError(f"{name} has shape {actual}; expected {expected}"
                                 + (f" or {(basis.n_basis_functions(),)}"
                                    if basis.batch_size() == 1 else ""))

        super().__init__(phi.dim())
        self.a, self.phi = a, phi
        self.c, self.psi = c, psi
        self.numerical_tolerance = numerical_tolerance
        self._renormalize_h = renormalize_h

        if register_modules:
            param_modules, coeff_modules = Basis.get_deduplicated_module_list([phi, psi])
            seen = {id(m) for m in (*param_modules, *coeff_modules)}
            coeff_modules = list(coeff_modules)
            for provider in (a, c):
                if getattr(provider, "is_module", lambda: False)() and id(provider) not in seen:
                    coeff_modules.append(provider)
                    seen.add(id(provider))
                for module in provider.parameter_modules():
                    if id(module) not in seen:
                        coeff_modules.append(module)
                        seen.add(id(module))
            self._param_modules = torch.nn.ModuleList(param_modules)
            self._coeff_modules = torch.nn.ModuleList(coeff_modules)

    def is_auto_normalized(self) -> bool:
        return self._renormalize_h

    def dtype_device(self):
        return self.phi.dtype_device()

    @classmethod
    def from_rff(cls, rff: "LinearRFF", c: Parameters, psi: Basis,
                 renormalize_h: bool = True, register_modules: bool = True):
        if not isinstance(rff, LinearRFF):
            raise TypeError("rff must be a LinearRFF")
        return cls(rff.a, rff.phi, c, psi,
                   numerical_tolerance=rff.numerical_tolerance,
                   renormalize_h=renormalize_h,
                   register_modules=register_modules)

    def norm_constant(self, Omega2=None, log=False):
        if Omega2 is None:
            Omega2 = self.phi.Omega2(self.psi)
        tol = self.numerical_tolerance
        a = as_vector(self.a(), numerical_tolerance=tol)
        c = as_vector(self.c(), numerical_tolerance=tol)
        overlap = as_vector(as_matrix(Omega2).matvec(c), numerical_tolerance=tol)
        return -torch.log((a * overlap).sum() + tol) if log else torch.exp(-torch.log((a * overlap).sum() + tol))

    def absorb_norm_constant(self) -> "LinearFF":
        """Return a unit-mass copy with ``Z`` folded into ``c`` and ``renormalize_h=False``.

        Same density as ``self`` when ``_renormalize_h`` was True, but
        ``norm_constant() ≈ 1`` so the unnormalized integral ``a Ω c`` is 1.
        """
        tol = self.numerical_tolerance
        Z = self.norm_constant()
        c = as_vector(self.c(), numerical_tolerance=tol)
        c_scaled = (Z * c).to_dense()
        if c_scaled.shape != self.c().shape:
            c_scaled = c_scaled.reshape(self.c().shape)
        return LinearFF(
            self.a,
            self.phi,
            FixedParameters(c_scaled),
            self.psi,
            numerical_tolerance=tol,
            renormalize_h=False,
            register_modules=False,
        )

    def log_density(self, x: torch.Tensor):
        tol = self.numerical_tolerance
        a = as_vector(self.a(), numerical_tolerance=tol)
        c = as_vector(self.c(), numerical_tolerance=tol)
        phi_raw = self.phi(x)
        psi_raw = phi_raw if self.psi is self.phi else self.psi(x)
        phi_x = as_vector(phi_raw, numerical_tolerance=tol)
        psi_x = as_vector(psi_raw, numerical_tolerance=tol)
        g_sum = (a * phi_x).sum().clamp_min(0)
        h_sum = (c * psi_x).sum().clamp_min(0)
        # Avoid a coarse numerical_tolerance floor when taking the logarithm.
        eps = torch.finfo(g_sum.dtype).tiny
        if self._renormalize_h:
            return self.norm_constant(log=True) + torch.log(g_sum + eps) + torch.log(h_sum + eps)
        else:
            return torch.log(g_sum + eps) + torch.log(h_sum + eps)

    def integrate(self, region: Hyperrectangle):
        """Integral of the (possibly normalized) belief over a Hyperrectangle.

        For a batched ``region`` of shape ``(batch, dim)``, returns a tensor of
        shape ``(batch,)`` with one mass per box.
        """
        dtype, device = self.dtype_device()
        lows = torch.as_tensor(region.low, dtype=dtype, device=device)
        highs = torch.as_tensor(region.high, dtype=dtype, device=device)
        if lows.shape != highs.shape or lows.shape[-1] != self.features:
            raise ValueError(
                f"region bounds must have shape ({self.features},) or "
                f"(batch, {self.features}), got low={tuple(lows.shape)}"
            )
        if bool((lows > highs).any()):
            raise ValueError("region.low must not exceed region.high")
        tol = self.numerical_tolerance
        gram = as_matrix(self.phi.Omega2(self.psi, domain=region))
        a = as_vector(self.a(), numerical_tolerance=tol)
        c = as_vector(self.c(), numerical_tolerance=tol)
        unnormalized_mass = (a * as_vector(gram.matvec(c), numerical_tolerance=tol)).sum()
        if self._renormalize_h:
            Z = torch.as_tensor(self.norm_constant(log=True), dtype=dtype, device=device)
            return unnormalized_mass * torch.exp(Z)
        else:
            return unnormalized_mass

    def log_marginal_density(self, x: torch.Tensor, marginal_dims: tuple[int, ...]):
        """Log p(x_remaining), integrating out the coordinates in marginal_dims.

        The marginal generally cannot be factorized into independent g and h
        factors. Its exact expression uses their cross-Gram on removed axes.
        """
        if not isinstance(self.phi, SeparableBasis) or not isinstance(self.psi, SeparableBasis):
            raise TypeError("marginal density requires SeparableBasis for phi and psi")
        marginal_dims = tuple(int(d) for d in marginal_dims)
        if len(set(marginal_dims)) != len(marginal_dims) or any(
            d < 0 or d >= self.features for d in marginal_dims
        ):
            raise ValueError("marginal_dims must contain distinct indices in [0, dim)")
        remaining = tuple(d for d in range(self.features) if d not in marginal_dims)
        if x.ndim != 2 or x.shape[1] != len(remaining):
            raise ValueError(f"x must have shape (n_data, {len(remaining)})")
        if not marginal_dims:
            return self.log_density(x)

        logged = isinstance(self.phi, NonnegativeBasis) and isinstance(self.psi, NonnegativeBasis)
        gram_dim = self.phi.Omega2_dim(self.psi, return_log=logged)
        selected = gram_dim[:, list(marginal_dims)]
        gram = selected.sum(dim=1).exp() if logged else selected.prod(dim=1)

        # Evaluate only the retained coordinate factors. The remaining entries
        # are interior placeholders required by the full-dimensional eval_dim API.
        full_x = x.new_full((x.shape[0], self.features), 0.5)
        index = torch.tensor(remaining, dtype=torch.long, device=x.device)
        full_x = full_x.index_copy(1, index, x)
        phi_remaining = (self.phi.eval_dim(full_x)[:, list(remaining)].prod(dim=1)
                         * Basis._coeff_tensor(self.phi.coeffs()))
        psi_remaining = (self.psi.eval_dim(full_x)[:, list(remaining)].prod(dim=1)
                         * Basis._coeff_tensor(self.psi.coeffs()))
        a = Basis._coeff_tensor(self.a())
        c = Basis._coeff_tensor(self.c())
        # (n_data,): a_i*c_j*Omega_ij(marginal_dims)*phi_i(x_R)*psi_j(x_R)
        marginal = torch.einsum('...ij,...i,...j->...',
                                gram * a[..., :, None] * c[..., None, :],
                                phi_remaining, psi_remaining)
        eps = torch.finfo(marginal.dtype).tiny
        log_p = torch.log(marginal.clamp_min(0) + eps)
        if self._renormalize_h:
            log_p = log_p + self.norm_constant(log=True)
        return log_p.reshape(-1)


# Quadratic models #

class QuadraticRFF(MarkovTransitionModel):
    r"""Normalized, positive quadratic rational Markov transition.

    p(y|x) = g(y)/g(x) * (phi(x) (x) psi(y))^T Q (phi(x) (x) psi(y)).

    LA : trainable dense factor (batch, m, m); A = LA LA^T + jitter I.
    LQ0: trainable dense factor (batch, m*n, m*n);
         Q0 = LQ0 LQ0^T + jitter I.

    Omega22(phi, psi) is a Matrix of shape (batch, m, m, n, n).
    R0 = contract_psi(Q0, C(A)); T = R0^{-1/2} A^{1/2};
    Q = (T (x) I)^T Q0 (T (x) I).

    Both factors are learned independently.  The principal matrix square roots
    are exact up to numerical floating-point error, not an approximation/truncation.
    """

    def __init__(self, LA: Parameters, phi: Basis, psi: Basis, LQ0: Parameters,
                 numerical_tolerance: float = 1e-20, pd_jitter: float = 1e-6,
                 register_modules: bool = True):
        if not isinstance(phi, Basis) or not isinstance(psi, Basis):
            raise TypeError('phi and psi must be Basis instances')
        if phi.dim() != psi.dim() or phi.batch_size() != psi.batch_size():
            raise ValueError('phi and psi must have matching dimensions and parameter batches')
        if pd_jitter <= 0:
            raise ValueError('pd_jitter must be strictly positive')
        m, n, batch = phi.n_basis_functions(), psi.n_basis_functions(), phi.batch_size()
        self._parameter_matrix(LA, m, batch, 'LA')
        self._parameter_matrix(LQ0, m*n, batch, 'LQ0')
        super().__init__(phi.dim())
        self.LA, self.LQ0 = LA, LQ0
        self.phi, self.psi = phi, psi
        # Consistency aliases for existing quadratic code.
        self.phi_basis, self.psi_basis = phi, psi
        self.numerical_tolerance = numerical_tolerance
        self.pd_jitter = pd_jitter
        if register_modules:
            param_modules, coeff_modules = Basis.get_deduplicated_module_list([phi, psi])
            seen = {id(mod) for mod in (*param_modules, *coeff_modules)}
            coeff_modules = list(coeff_modules)
            for provider in (LA, LQ0):
                if provider is None:
                    continue
                if getattr(provider, 'is_module', lambda: False)() and id(provider) not in seen:
                    coeff_modules.append(provider)
                    seen.add(id(provider))
                for mod in provider.parameter_modules():
                    if id(mod) not in seen:
                        coeff_modules.append(mod)
                        seen.add(id(mod))
            self._param_modules = torch.nn.ModuleList(param_modules)
            self._coeff_modules = torch.nn.ModuleList(coeff_modules)

    def dtype_device(self):
        return self.phi.dtype_device()

    @staticmethod
    def _parameter_matrix(provider, size: int, batch_size: int, name: str, **context) -> DenseMatrix:
        """Read a dense matrix parameter, checking its trailing dimensions."""
        if not (callable(provider) and hasattr(provider, 'is_trainable')
                and hasattr(provider, 'parameter_modules')):
            raise TypeError(f"{name} must be a Parameters-like matrix provider")
        value = as_matrix(provider(**context))
        if not isinstance(value, DenseMatrix):
            raise TypeError(f"{name} must return a dense matrix")
        dense = value.to_dense()
        if dense.shape[-2:] != (size, size):
            raise ValueError(
                f"{name} trailing shape must be ({size}, {size}), got {tuple(dense.shape)}"
            )
        if dense.ndim == 2:
            if batch_size != 1 and not context:
                raise ValueError(
                    f"{name} has shape {tuple(dense.shape)}; expected ({batch_size}, {size}, {size})"
                )
            return DenseMatrix(dense.unsqueeze(0))
        return value

    def _spd_matrix(self, provider, size: int, name: str, **context) -> DenseMatrix:
        """Build A, Q0, or V as L L^T + jitter I with full autograd support."""
        factor = self._parameter_matrix(provider, size, self.phi.batch_size(), name, **context)
        dense = factor.to_dense()
        spd = factor @ factor.T
        return DenseMatrix(spd.to_dense() + self.pd_jitter * torch.eye(
            size, dtype=dense.dtype, device=dense.device
        ))

    def get_A(self, **context) -> Matrix:
        return self._spd_matrix(self.LA, self.phi.n_basis_functions(), 'LA', **context)

    def get_Q0(self, **context) -> Matrix:
        m, n = self.phi.n_basis_functions(), self.psi.n_basis_functions()
        return self._spd_matrix(self.LQ0, m*n, 'LQ0', **context)

    def get_C(self, A: Matrix = None, **context) -> Matrix:
        """C(A)[a,b] = integral g(y) psi_a(y) psi_b(y) dy."""
        A = self.get_A(**context) if A is None else as_matrix(A)
        omega = as_matrix(self.phi.Omega22(self.psi, **context))
        return omega.contract_batch_matrix(A)

    def get_R0(self, Q0: Matrix = None, C: Matrix = None, **context) -> Matrix:
        """R0[i,j] = Tr(Q0[i,:,j,:] C)."""
        Q0 = self.get_Q0(**context) if Q0 is None else as_matrix(Q0)
        C = self.get_C(**context) if C is None else as_matrix(C)
        m, n = self.phi.n_basis_functions(), self.psi.n_basis_functions()
        batch = Q0.to_dense().shape[:-2]
        blocks = Q0.to_dense().reshape(*batch, m, n, m, n).movedim(-3, -2)
        return DenseMatrix((blocks * C.to_dense()[..., None, None, :, :]).sum((-2, -1)))

    def get_T(self, A: Matrix = None, R0: Matrix = None, **context) -> Matrix:
        A = self.get_A(**context) if A is None else as_matrix(A)
        R0 = self.get_R0(C=self.get_C(A, **context), **context) if R0 is None else as_matrix(R0)
        # The order is essential: T^T R0 T = A.
        return R0.sqrt(inverse=True) @ A.sqrt()

    def get_normalization(self, **context):
        A = self.get_A(**context)
        C = self.get_C(A, **context)
        Q0 = self.get_Q0(**context)
        R0 = self.get_R0(Q0, C, **context)
        T = self.get_T(A, R0, **context)
        return A, C, Q0, R0, T

    def get_Q(self, Q0: Matrix = None, T: Matrix = None, **context) -> Matrix:
        """Return the normalized SOS Gram Q, without a dense Kronecker matrix."""
        if Q0 is None or T is None:
            _, _, q0, _, t = self.get_normalization(**context)
            Q0 = q0 if Q0 is None else as_matrix(Q0)
            T = t if T is None else as_matrix(T)
        else:
            Q0, T = as_matrix(Q0), as_matrix(T)
        m, n = self.phi.n_basis_functions(), self.psi.n_basis_functions()
        v = Q0.to_dense()
        qb = v.reshape(*v.shape[:-2], m, n, m, n)
        transformed = torch.einsum(
            '...ki,...kalb,...lj->...iajb', T.to_dense(), qb, T.to_dense()
        )
        return DenseMatrix(transformed.reshape(*v.shape[:-2], m*n, m*n))

    def log_density(self, xp: torch.Tensor, *, conditioner: torch.Tensor, **context : torch.Tensor):
        A, _, Q0, _, T = self.get_normalization(**context)
        Q = self.get_Q(Q0, T)
        phi_x = self.phi(conditioner, **context)
        phi_y = self.phi(xp, **context)
        psi_y = self.psi(xp, **context)
        phi_x = phi_x.to_dense() if hasattr(phi_x, 'to_dense') else phi_x
        phi_y = phi_y.to_dense() if hasattr(phi_y, 'to_dense') else phi_y
        psi_y = psi_y.to_dense() if hasattr(psi_y, 'to_dense') else psi_y
        u = torch.einsum('bi,bj->bij', phi_x, psi_y).reshape(phi_x.shape[0], -1)
        eps = torch.finfo(phi_x.dtype).tiny
        g_x = torch.einsum('...i,...ij,...j->...', phi_x, A.to_dense(), phi_x).clamp_min(eps)
        g_y = torch.einsum('...i,...ij,...j->...', phi_y, A.to_dense(), phi_y).clamp_min(eps)
        f = torch.einsum('...i,...ij,...j->...', u, Q.to_dense(), u).clamp_min(eps)
        return (torch.log(g_y) + torch.log(f) - torch.log(g_x)).reshape(-1)

    def _propagate_V(self, Q0: Matrix, T: Matrix, Omega22_transition: Matrix, V: Matrix) -> Matrix:
        r"""Core SOS coefficient update.

        D(V)[i,j] = integral phi_i(x) phi_j(x) psi0(x)^T V psi0(x) dx.
        V_next = sum_kl [T D(V) T^T]_kl Q0[k,:,l,:].
        """
        D = DenseMatrix(Omega22_transition.frobenius_inner(
            DenseMatrix(V.to_dense()[..., None, None, :, :])
        ))
        weighted_D = (T @ D) @ T.T
        m, n = self.phi.n_basis_functions(), self.psi.n_basis_functions()
        q0 = Q0.to_dense()
        qb = q0.reshape(*q0.shape[:-2], m, n, m, n).movedim(-3, -2)  # (..., m, m, n, n)
        return DenseMatrix(qb).contract_batch_matrix(weighted_D)

    def propagate(self, belief: 'QuadraticFF') -> 'QuadraticFF':
        """Exact one-step dense SOS propagation, preserving PSD and total mass.

        Normalization (Q0, T) uses Omega22 between the RFF bases; the transition
        Gram uses Omega22 between the RFF input basis and the belief basis.
        Apply Z only when the belief renormalizes; otherwise V already carries
        the intended (possibly unnormalized) scale.
        """
        if not isinstance(belief, QuadraticFF):
            raise TypeError(f'QuadraticRFF.propagate expects QuadraticFF, got {type(belief).__name__}')
        if belief.LA is not self.LA or belief.phi is not self.phi:
            raise ValueError('belief must share LA and phi with transition (use QuadraticFF.from_rff)')

        _, _, Q0, _, T = self.get_normalization()
        V = belief.get_V()
        if belief.is_auto_normalized():
            Z = belief.norm_constant()
            V = DenseMatrix(V.to_dense() * Z[..., None, None])

        # Omega22 between RFF input basis and belief basis for transition
        Omega22_transition = as_matrix(self.phi.Omega22(belief.psi))

        Vnext = self._propagate_V(Q0, T, Omega22_transition, V)

        # Use the already normalized, positive result, not a newly learned factor.
        return QuadraticFF(
            self.LA, self.phi, None, self.psi,
            V_fixed=FixedParameters(Vnext.to_dense()),
            numerical_tolerance=belief.numerical_tolerance,
            pd_jitter=self.pd_jitter, renormalize_h=False,
            register_modules=False,
        )

    def propagate_set(self, belief: 'QuadraticFF', set: Hyperrectangle) -> 'QuadraticFF':
        if not isinstance(belief, QuadraticFF):
            raise TypeError(
                'QuadraticRFF.propagate_set expects QuadraticFF, got '
                f'{type(belief).__name__}'
            )
        if belief.LA is not self.LA or belief.phi is not self.phi:
            raise ValueError('belief must share LA and phi with transition (use QuadraticFF.from_rff)')

        _, _, Q0, _, T = self.get_normalization()
        V = belief.get_V()
        if belief.is_auto_normalized():
            Z = belief.norm_constant()
            V = DenseMatrix(V.to_dense() * Z[..., None, None])

        # Omega22 restricted to the set
        Omega22_set_transition = as_matrix(self.phi.Omega22(belief.psi, domain=set))

        set_prop_V = self._propagate_V(Q0, T, Omega22_set_transition, V)
        Vnext = set_prop_V.to_dense().sum(dim=0)

        return QuadraticFF(
            self.LA, self.phi, None, self.psi,
            V_fixed=FixedParameters(Vnext),
            numerical_tolerance=belief.numerical_tolerance,
            pd_jitter=self.pd_jitter, renormalize_h=False,
            register_modules=False,
        )

    def propagate_set_complement(self, belief: 'QuadraticFF', set: Hyperrectangle) -> 'QuadraticFF':
        if not isinstance(belief, QuadraticFF):
            raise TypeError(
                'QuadraticRFF.propagate_set_complement expects QuadraticFF, got '
                f'{type(belief).__name__}'
            )
        if belief.LA is not self.LA or belief.phi is not self.phi:
            raise ValueError('belief must share LA and phi with transition (use QuadraticFF.from_rff)')

        full_prop = self.propagate(belief)
        set_prop = self.propagate_set(belief, set)
        Vnext = full_prop.get_V().to_dense() - set_prop.get_V().to_dense()

        return QuadraticFF(
            self.LA, self.phi, None, self.psi,
            V_fixed=FixedParameters(Vnext),
            numerical_tolerance=belief.numerical_tolerance,
            pd_jitter=self.pd_jitter, renormalize_h=False,
            register_modules=False,
        )

    def weight_params(self):
        return itertools.chain(self.LA.parameter_modules(), self.LQ0.parameter_modules())

    def basis_params(self):
        return itertools.chain(self.phi.parameters(), self.psi.parameters())


class QuadraticFF(DensityModel):
    r"""SOS belief: p(x) = (phi^T A phi)(psi^T V psi).

    LA is the *same* provider used by QuadraticRFF. LV is a learned dense
    factor (batch, n, n). Propagated beliefs hold their computed Gram matrix
    in a FixedParameters provider, retaining the autograd graph.
    Trainable V is automatically normalized by its exact fourth-order moment.
    """

    def __init__(self, LA: Parameters, phi: Basis, LV: Parameters | None, psi: Basis,
                 numerical_tolerance: float = 1e-20, pd_jitter: float = 1e-6,
                 renormalize_h: bool = True, register_modules: bool = True,
                 V_fixed: Parameters | torch.Tensor | Matrix | None = None):
        if not isinstance(phi, Basis) or not isinstance(psi, Basis):
            raise TypeError('phi and psi must be Basis instances')
        if phi.dim() != psi.dim() or phi.batch_size() != psi.batch_size():
            raise ValueError('phi and psi must have matching dimension and parameter batch')
        m, n, batch = phi.n_basis_functions(), psi.n_basis_functions(), phi.batch_size()
        self._parameter_matrix(LA, m, batch, 'LA')
        if (LV is None) == (V_fixed is None):
            raise ValueError('provide exactly one of LV (trainable) or V_fixed')
        if LV is not None:
            self._parameter_matrix(LV, n, batch, 'LV')
        else:
            # A fixed provider holds the computed Gram matrix, not its factor.
            # FixedParameters stores the tensor unchanged, preserving autograd.
            if not isinstance(V_fixed, Parameters):
                V_fixed = FixedParameters(as_matrix(V_fixed).to_dense())
            fixed = self._parameter_matrix(V_fixed, n, batch, 'V_fixed').to_dense()
            if fixed.shape != (batch, n, n):
                raise ValueError(f'V_fixed has shape {tuple(fixed.shape)}, expected {(batch, n, n)}')
        super().__init__(phi.dim())
        self.LA, self.LV = LA, LV
        self.phi, self.psi = phi, psi
        self.phi_basis, self.psi_basis = phi, psi
        self.numerical_tolerance = numerical_tolerance
        self.pd_jitter = pd_jitter
        self._renormalize_h = renormalize_h
        self.V_fixed = V_fixed
        if register_modules:
            param_modules, coeff_modules = Basis.get_deduplicated_module_list([phi, psi])
            seen = {id(mod) for mod in (*param_modules, *coeff_modules)}
            coeff_modules = list(coeff_modules)
            for provider in (LA, LV, V_fixed):
                if provider is None:
                    continue
                if getattr(provider, 'is_module', lambda: False)() and id(provider) not in seen:
                    coeff_modules.append(provider)
                    seen.add(id(provider))
                for mod in provider.parameter_modules():
                    if id(mod) not in seen:
                        coeff_modules.append(mod)
                        seen.add(id(mod))
            self._param_modules = torch.nn.ModuleList(param_modules)
            self._coeff_modules = torch.nn.ModuleList(coeff_modules)

    @classmethod
    def from_rff(cls, rff: QuadraticRFF, LV: Parameters, psi0_basis: Basis,
                 renormalize_h: bool = True, register_modules: bool = True):
        if not isinstance(rff, QuadraticRFF):
            raise TypeError('rff must be QuadraticRFF')
        return cls(
            rff.LA, rff.phi, LV, psi0_basis,
            numerical_tolerance=rff.numerical_tolerance, pd_jitter=rff.pd_jitter,
            renormalize_h=renormalize_h, register_modules=register_modules,
        )

    def dtype_device(self):
        return self.phi.dtype_device()

    @staticmethod
    def _parameter_matrix(provider, size: int, batch_size: int, name: str, **context) -> DenseMatrix:
        """Read a dense matrix parameter, checking its trailing dimensions."""
        if not (callable(provider) and hasattr(provider, 'is_trainable')
                and hasattr(provider, 'parameter_modules')):
            raise TypeError(f"{name} must be a Parameters-like matrix provider")
        value = as_matrix(provider(**context))
        if not isinstance(value, DenseMatrix):
            raise TypeError(f"{name} must return a dense matrix")
        dense = value.to_dense()
        if dense.shape[-2:] != (size, size):
            raise ValueError(
                f"{name} trailing shape must be ({size}, {size}), got {tuple(dense.shape)}"
            )
        if dense.ndim == 2:
            if batch_size != 1 and not context:
                raise ValueError(
                    f"{name} has shape {tuple(dense.shape)}; expected ({batch_size}, {size}, {size})"
                )
            return DenseMatrix(dense.unsqueeze(0))
        return value

    def _spd_matrix(self, provider, size: int, name: str, **context) -> DenseMatrix:
        """Build A, Q0, or V as L L^T + jitter I with full autograd support."""
        factor = self._parameter_matrix(provider, size, self.phi.batch_size(), name, **context)
        dense = factor.to_dense()
        spd = factor @ factor.T
        return DenseMatrix(spd.to_dense() + self.pd_jitter * torch.eye(
            size, dtype=dense.dtype, device=dense.device
        ))

    def get_A(self) -> Matrix:
        return self._spd_matrix(self.LA, self.phi.n_basis_functions(), 'LA')

    def get_V(self, normalized: bool = False) -> Matrix:
        if self.LV is None:
            V = self._parameter_matrix(self.V_fixed, self.psi.n_basis_functions(),
                                       self.psi.batch_size(), 'V_fixed')
        else:
            V = self._spd_matrix(self.LV, self.psi.n_basis_functions(), 'LV')
        # ``normalized`` requests a unit-mass Gram; ``_renormalize_h`` decides
        # whether that request is honored (same gate as density / integrate).
        if normalized and self._renormalize_h:
            tol = self.numerical_tolerance
            mass = self._mass(V)
            Z = torch.exp(-torch.log(mass + tol))
            V = DenseMatrix(V.to_dense() * Z[..., None, None])
        return V

    def _mass(self, V: Matrix, omega=None):
        omega = as_matrix(self.phi.Omega22(self.psi)) if omega is None else as_matrix(omega)
        C = omega.contract_batch_matrix(self.get_A())
        return C.frobenius_inner(V)

    def is_auto_normalized(self) -> bool:
        return self._renormalize_h

    def norm_constant(self, Omega22=None, log=False):
        """Always return Z = 1 / mass(V); ``_renormalize_h`` gates applying it."""
        tol = self.numerical_tolerance
        mass = self._mass(self.get_V(), omega=Omega22)
        safe = mass + tol
        return -torch.log(safe) if log else torch.exp(-torch.log(safe))

    def log_density(self, x: torch.Tensor, **contexts):
        phi = self.phi(x)
        psi = self.psi(x)
        phi = phi.to_dense() if hasattr(phi, 'to_dense') else phi
        psi = psi.to_dense() if hasattr(psi, 'to_dense') else psi
        eps = torch.finfo(phi.dtype).tiny
        g = torch.einsum('...i,...ij,...j->...', phi, self.get_A().to_dense(), phi).clamp_min(eps)
        h = torch.einsum('...i,...ij,...j->...', psi, self.get_V().to_dense(), psi).clamp_min(eps)
        log_p = torch.log(g) + torch.log(h)
        if self._renormalize_h:
            log_p = log_p + self.norm_constant(log=True)
        return log_p.reshape(-1)

    def weight_params(self):
        if self.LV is None:
            return []
        return self.LV.parameter_modules()

    def basis_params(self):
        return self.psi.parameters()

    def integrate(self, region: Hyperrectangle):
        """Integral over a Hyperrectangle via the restricted fourth-order Gram.

        For a batched ``region`` of shape ``(batch, dim)``, returns a tensor of
        shape ``(batch,)`` with one mass per box. When ``_renormalize_h`` is
        False the unnormalized mass is returned (mirrors ``LinearFF``).
        """
        dtype, device = self.dtype_device()
        lows = torch.as_tensor(region.low, dtype=dtype, device=device)
        highs = torch.as_tensor(region.high, dtype=dtype, device=device)
        if lows.shape != highs.shape or lows.shape[-1] != self.features:
            raise ValueError(
                f"region bounds must have shape ({self.features},) or "
                f"(batch, {self.features}), got low={tuple(lows.shape)}"
            )
        if bool((lows > highs).any()):
            raise ValueError("region.low must not exceed region.high")
        omega = self.phi.Omega22(self.psi, domain=region)
        unnormalized_mass = self._mass(self.get_V(), omega=omega)
        if self._renormalize_h:
            Z = self.norm_constant()
            return unnormalized_mass * Z
        return unnormalized_mass

    def log_marginal_density(self, x: torch.Tensor, marginal_dims: tuple[int, ...]):
        """Exact SOS marginal using per-coordinate fourth-order Gram tensors."""
        if not isinstance(self.phi, SeparableBasis) or not isinstance(self.psi, SeparableBasis):
            raise TypeError('marginal density requires SeparableBasis for phi and psi')
        marginal_dims = tuple(int(d) for d in marginal_dims)
        if len(set(marginal_dims)) != len(marginal_dims) or any(
            d < 0 or d >= self.features for d in marginal_dims
        ):
            raise ValueError("marginal_dims must contain distinct indices in [0, dim)")
        remaining = tuple(d for d in range(self.features) if d not in marginal_dims)
        if x.ndim != 2 or x.shape[1] != len(remaining):
            raise ValueError(f"x must have shape (n_data, {len(remaining)})")
        if not marginal_dims:
            return self.log_density(x)

        logged = isinstance(self.phi, NonnegativeBasis) and isinstance(self.psi, NonnegativeBasis)
        gram_dim = self.phi.Omega22_dim(self.psi, return_log=logged)
        selected = gram_dim[:, list(marginal_dims)]
        gram = selected.sum(dim=1).exp() if logged else selected.prod(dim=1)

        full_x = x.new_full((x.shape[0], self.features), 0.5)
        index = torch.tensor(remaining, dtype=torch.long, device=x.device)
        full_x = full_x.index_copy(1, index, x)
        phi_remaining = (self.phi.eval_dim(full_x)[:, list(remaining)].prod(dim=1)
                         * Basis._coeff_tensor(self.phi.coeffs()))
        psi_remaining = (self.psi.eval_dim(full_x)[:, list(remaining)].prod(dim=1)
                         * Basis._coeff_tensor(self.psi.coeffs()))
        A = self.get_A().to_dense()
        V = self.get_V(normalized=True).to_dense()
        # Contract phi_i*phi_j and psi_k*psi_l on retained coordinates,
        # and Omega22_dim over all marginalized coordinates.
        p = torch.einsum('...ijkl,...ij,...kl->...', gram,
                         A * phi_remaining[..., :, None] * phi_remaining[..., None, :],
                         V * psi_remaining[..., :, None] * psi_remaining[..., None, :])
        eps = torch.finfo(p.dtype).tiny
        return torch.log(p.clamp_min(0) + eps).reshape(-1)
