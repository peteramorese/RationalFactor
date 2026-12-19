"""Load a saved NeuralBeliefLRFF model package and compare belief rollouts to MC.

Run from the repository root:

    PYTHONPATH=src python scripts/experiments/neural_rff/test_rollouts.py [model_name]

Pass just the model's random name suffix (e.g. ``skill-million`` or ``million``);
the ``lrff_model-`` prefix and ``models/experiments/neural_rff/`` directory are
assumed automatically. If omitted, loads the most recent ``lrff_model-*.pt``.
"""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from motion_planning.mdp import NeuralBeliefLRFF
from normalizing_flow.composite_model import CompositeConditionalModel
from normalizing_flow.transforms import SeparableAffineTransform
from rational_factor.models.basis_functions import SeparableGaussianBasis
from rational_factor.models.belief_encoders import MomentEncoder
from rational_factor.models.factor_forms import LinearFF
from rational_factor.models.parameters import FixedParameters, PositiveParameters, TrainableParameters
from rational_factor.systems.problems import OPEN_LOOP_OBSERVABLE_PROBLEMS
from rational_factor.tools.checkpoint import (
    load_model_package,
    load_modules,
    resolve_model_package_path,
)


# ---------------------------------------------------------------------------
# Evaluation settings (edit these values or pass a model name on argv)
# ---------------------------------------------------------------------------
model_name: str | None = None
seed = 13
use_gpu = torch.cuda.is_available()
output_dir = Path("figures/neural_rff")

horizon = 15
n_test = 1200
n_test_rollouts = 3

plot_grid_points = 100
plot_contour_levels = 12
plot_dpi = 170


def _affine_linear_ff(belief: LinearFF, wrap: SeparableAffineTransform, *, inverse: bool = False) -> LinearFF:
    def _map_basis(basis: SeparableGaussianBasis) -> SeparableGaussianBasis:
        mu, std = basis.means_stds()
        scale = wrap.scale.to(device=mu.device, dtype=mu.dtype).view(1, -1, 1)
        shift = wrap.shift.to(device=mu.device, dtype=mu.dtype).view(1, -1, 1)
        abs_scale = scale.abs().clamp_min(torch.finfo(mu.dtype).tiny)
        if inverse:
            return SeparableGaussianBasis(FixedParameters((mu - shift) / scale), FixedParameters(std / abs_scale))
        return SeparableGaussianBasis(FixedParameters(scale * mu + shift), FixedParameters(abs_scale * std))

    phi_t = _map_basis(belief.phi)
    psi_t = phi_t if belief.phi is belief.psi else _map_basis(belief.psi)
    return LinearFF(
        FixedParameters(belief.a()), phi_t, FixedParameters(belief.c()), psi_t,
        numerical_tolerance=belief.numerical_tolerance,
        renormalize_h=belief.is_auto_normalized(),
        register_modules=False,
    )


def _resolve_checkpoint_path() -> Path:
    name = sys.argv[1] if len(sys.argv) > 1 else model_name
    return resolve_model_package_path(__file__, name, prefix="lrff_model")


def _build_and_load(pkg: dict, device: torch.device):
    problem_name = pkg["problem"]
    cfg = pkg["config"]
    dtype = getattr(torch, cfg.get("dtype", "float64"))

    problem = OPEN_LOOP_OBSERVABLE_PROBLEMS[problem_name]
    system = problem.system
    dim = system.dim()
    action_dim = system.control_dim()

    n_g_basis = cfg["n_g_basis"]
    n_psi_basis = cfg["n_psi_basis"]

    phi_means = TrainableParameters.random_init(shape=(1, dim, n_g_basis))
    phi_stds = PositiveParameters.random_init(
        shape=(1, dim, n_g_basis), mean=1.0, std=0.1, epsilon=0.0
    )
    phi_basis = SeparableGaussianBasis(mean_params=phi_means, std_params=phi_stds, coeffs=None)

    g_coeffs = PositiveParameters.random_init(
        shape=(1, n_g_basis), mean=1.0, std=1.0, epsilon=1e-3
    )
    h0_coeffs = PositiveParameters.random_init(
        shape=(1, n_psi_basis), mean=1.0, std=1.0, epsilon=1e-3
    )
    belief = LinearFF(
        g_coeffs,
        phi_basis,
        h0_coeffs,
        phi_basis,
        numerical_tolerance=problem.numerical_tolerance,
        renormalize_h=True,
    ).to(device=device, dtype=dtype)

    encoder = MomentEncoder(
        dim=dim,
        encoding_dim=cfg["encoding_dim"],
        mean_scale=cfg["encoder_mean_scale"],
        cov_scale=cfg["encoder_cov_scale"],
        hidden_features=cfg["encoder_hidden_features"],
        num_hidden_layers=cfg["encoder_hidden_layers"],
        min_std=cfg.get("encoder_min_std"),
    )
    scale = cfg.get("transform_scale", [1.0] * dim)
    shift = cfg.get("transform_shift", [0.0] * dim)
    wrap = SeparableAffineTransform(
        dim,
        torch.tensor(scale, dtype=dtype, device=device),
        torch.tensor(shift, dtype=dtype, device=device),
        trainable=bool(cfg.get("trainable_transform", False)),
    )
    model = CompositeConditionalModel(
        NeuralBeliefLRFF(
            features=dim,
            action_features=action_dim,
            encoder=encoder,
            n_g_basis=n_g_basis,
            n_psi_basis=n_psi_basis,
            hidden_features=cfg["model_hidden_features"],
            num_hidden_layers=cfg["model_hidden_layers"],
            min_std=cfg["model_min_std"],
            center_psi_on_belief_mean=cfg["center_psi_on_belief_mean"],
        ),
        context_features=dim,
        transform=wrap,
        transform_conditioner=True,
    ).to(device=device, dtype=dtype)

    load_modules(pkg, {"belief": belief})
    saved_model = pkg["modules"]["model"]
    if any(k.startswith("base_density.") or k.startswith("transform.") for k in saved_model):
        model.load_state_dict(saved_model, strict=False)
    else:
        model.base_density.load_state_dict(saved_model)
    belief.eval()
    model.eval()
    return problem_name, problem, belief, model, dtype


def main():
    torch.manual_seed(seed)
    device = torch.device("cuda" if use_gpu and torch.cuda.is_available() else "cpu")

    ckpt_path = _resolve_checkpoint_path()
    print(f"Loading model package from {ckpt_path}")
    pkg = load_model_package(ckpt_path, map_location=device)
    problem_name, problem, belief, model, dtype = _build_and_load(pkg, device)

    system = problem.system
    dim = system.dim()
    action_dim = system.control_dim()
    state_labels = [system.state_label(i) for i in range(dim)]

    low_u = problem.control_limits.low.to(device=device, dtype=dtype)
    high_u = problem.control_limits.high.to(device=device, dtype=dtype)

    output_dir.mkdir(parents=True, exist_ok=True)
    marginals_list = problem.plot_marginals_list
    if not marginals_list:
        raise ValueError("problem.plot_marginals_list is empty")
    n_slices = horizon + 1
    n_marginals = len(marginals_list)
    plot_region = problem.plot_region()

    marginal_grids = []
    for x_dim, y_dim in marginals_list:
        keep = (x_dim, y_dim)
        integrate_out = tuple(d for d in range(dim) if d not in keep)
        remaining = tuple(d for d in range(dim) if d not in integrate_out)
        x_lo, x_hi = plot_region.low[x_dim].item(), plot_region.high[x_dim].item()
        y_lo, y_hi = plot_region.low[y_dim].item(), plot_region.high[y_dim].item()
        x_lin = np.linspace(x_lo, x_hi, plot_grid_points)
        y_lin = np.linspace(y_lo, y_hi, plot_grid_points)
        X, Y = np.meshgrid(x_lin, y_lin)
        col_map = {x_dim: X.ravel(), y_dim: Y.ravel()}
        xy = torch.tensor(
            np.stack([col_map[d] for d in remaining], axis=1),
            dtype=dtype,
            device=device,
        )
        marginal_grids.append((x_dim, y_dim, integrate_out, x_lo, x_hi, y_lo, y_hi, X, Y, xy))

    plot_paths = []
    rollout_lls = [[] for _ in range(horizon)]
    mc_init = problem.initial_state_sampler(n_test).to(device=device, dtype=dtype)
    for r in range(n_test_rollouts):
        test_actions = low_u + torch.rand(
            horizon, action_dim, device=device, dtype=dtype
        ) * (high_u - low_u)
        mc = mc_init.clone()
        beliefs = [belief]
        particles = [mc]
        with torch.no_grad():
            wrap = model.transform
            inner = model.base_density
            for t, action in enumerate(test_actions):
                next_z = inner.propagate(_affine_linear_ff(beliefs[-1], wrap), action)
                beliefs.append(_affine_linear_ff(next_z, wrap, inverse=True))
                noise = system._v_dist.sample((n_test,)).to(device=device, dtype=dtype)
                mc = system.next_state(mc, action.expand(n_test, -1), noise)
                particles.append(mc)
                rollout_lls[t].append(beliefs[-1].log_density(mc).mean().item())

        fig, axes = plt.subplots(
            2 * n_marginals,
            n_slices,
            figsize=(2.6 * n_slices, 2.6 * 2 * n_marginals),
            squeeze=False,
        )
        for m_idx, (x_dim, y_dim, integrate_out, x_lo, x_hi, y_lo, y_hi, X, Y, xy) in enumerate(marginal_grids):
            mc_row = 2 * m_idx
            belief_row = 2 * m_idx + 1
            pair_label = f"{state_labels[x_dim]}-{state_labels[y_dim]}"

            for t in range(n_slices):
                ax_mc = axes[mc_row, t]
                ax_b = axes[belief_row, t]
                samples = particles[t]
                ax_mc.scatter(
                    samples[:, x_dim].detach().cpu().numpy(),
                    samples[:, y_dim].detach().cpu().numpy(),
                    s=2,
                    alpha=0.5,
                )
                ax_mc.set_xlim(x_lo, x_hi)
                ax_mc.set_ylim(y_lo, y_hi)

                with torch.no_grad():
                    beliefs[t].eval()
                    density = beliefs[t].marginal_density(xy, integrate_out)
                    Z = density.detach().cpu().numpy().reshape(X.shape)

                ax_b.contourf(X, Y, Z, levels=plot_contour_levels)
                ax_b.contour(X, Y, Z, levels=plot_contour_levels, colors="white", linewidths=0.5)
                ax_b.set_xlim(x_lo, x_hi)
                ax_b.set_ylim(y_lo, y_hi)

                if t == 0:
                    ax_mc.set_ylabel(f"{pair_label}\nMC")
                    ax_b.set_ylabel(f"{pair_label}\nbelief")
                if m_idx == 0:
                    ax_mc.set_title(f"t={t}")
                ax_b.set_xlabel(state_labels[x_dim])
                ax_mc.set_xticks([])
                if t > 0:
                    ax_mc.set_yticks([])
                    ax_b.set_yticks([])

        fig.suptitle(f"{problem_name} — random control rollout {r + 1}/{n_test_rollouts}")
        fig.tight_layout()
        plot_path = output_dir / f"{problem_name}_belief_rollout_vs_mc_rollout{r + 1}.png"
        fig.savefig(plot_path, dpi=plot_dpi)
        plt.close(fig)
        plot_paths.append(plot_path)

    per_step_ll = [sum(vals) / len(vals) for vals in rollout_lls]
    avg_ll = sum(per_step_ll) / len(per_step_ll)
    print(
        f"Test propagated avg LL (t=1..{horizon}, {n_test_rollouts} rollouts): "
        f"{avg_ll:.4f} | per step: {[round(v, 3) for v in per_step_ll]}"
    )
    print(f"Saved {', '.join(str(p) for p in plot_paths)}")


if __name__ == "__main__":
    main()
