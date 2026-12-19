"""Optimize an open-loop controller via gradient descent on a saved NeuralBeliefLRFF.

Run from the repository root:

    PYTHONPATH=src python scripts/experiments/neural_rff/lrff_planner_gd.py [model_name]

Pass just the model's random name suffix (e.g. ``skill-million`` or ``hot``);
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

from motion_planning.controller import TrainableController
from motion_planning.mdp import NeuralBeliefLRFF
from motion_planning.objectives import (
    probability_of_reach_avoid_safe,
    reach_avoid_safe_probabilities,
)
from normalizing_flow.composite_model import CompositeConditionalModel
from normalizing_flow.transforms import SeparableAffineTransform
from rational_factor.models.basis_functions import SeparableGaussianBasis
from rational_factor.models.belief_encoders import MomentEncoder
from rational_factor.models.factor_forms import LinearFF
from rational_factor.models.parameters import FixedParameters, PositiveParameters, TrainableParameters
from rational_factor.systems.base import sample_trajectories_without_collisions
from rational_factor.systems.problems import OPEN_LOOP_OBSERVABLE_PROBLEMS
from rational_factor.tools.checkpoint import (
    load_model_package,
    load_modules,
    resolve_model_package_path,
)
from rational_factor.tools.set import Hyperrectangle


# ---------------------------------------------------------------------------
# Planning & plotting settings
# ---------------------------------------------------------------------------
model_name: str | None = None
seed = 13
use_gpu = torch.cuda.is_available()
output_dir = Path("figures/neural_rff")

ctrl_epochs = 30
ctrl_lr = 5e-1
ctrl_init_std = 0.1

plot_grid_points = 50
plot_contour_levels = 10
plot_dpi = 200


def _square_ranges(
    x_range: tuple[float, float], y_range: tuple[float, float]
) -> tuple[tuple[float, float], tuple[float, float]]:
    x_mid = 0.5 * (x_range[0] + x_range[1])
    y_mid = 0.5 * (y_range[0] + y_range[1])
    half_span = 0.5 * max(x_range[1] - x_range[0], y_range[1] - y_range[0])
    return (x_mid - half_span, x_mid + half_span), (y_mid - half_span, y_mid + half_span)


def _draw_boxes(ax, region: Hyperrectangle | None, x_dim: int, y_dim: int, **rect_kw):
    if region is None:
        return
    lows = region.low.detach().cpu().numpy()
    highs = region.high.detach().cpu().numpy()
    if lows.ndim == 1:
        lows, highs = lows[None, :], highs[None, :]
    for lo, hi in zip(lows, highs):
        ax.add_patch(
            plt.Rectangle(
                (lo[x_dim], lo[y_dim]),
                hi[x_dim] - lo[x_dim],
                hi[y_dim] - lo[y_dim],
                fill=False,
                **rect_kw,
            )
        )


def plot_marginal_mc_vs_belief(
    problem,
    beliefs,
    traj_data,
    *,
    obstacles: Hyperrectangle | None = None,
    goal: Hyperrectangle | None = None,
    reach_belief: list[float] | None = None,
    reach_mc: list[float] | None = None,
    n_points: int = 50,
    contour_levels: int = 10,
    scatter_kwargs: dict | None = None,
):
    """For each 2D plot marginal, plot MC samples (top) vs belief density (bottom)."""
    marginals_list = problem.plot_marginals_list
    if not marginals_list:
        raise ValueError("problem.plot_marginals_list is empty")

    n_slices = len(beliefs)
    n_marginals = len(marginals_list)
    assert len(traj_data) == n_slices, "traj_data must have same length as beliefs"
    if reach_belief is not None:
        assert len(reach_belief) == n_slices
    if reach_mc is not None:
        assert len(reach_mc) == n_slices

    scatter_kwargs = {"s": 1, "alpha": 0.5, **(scatter_kwargs or {})}
    fig, axes = plt.subplots(
        2 * n_marginals,
        n_slices,
        figsize=(2.4 * n_slices, 2.4 * 2 * n_marginals),
        squeeze=False,
    )

    dim = problem.system.dim()
    for m_idx, (x_dim, y_dim) in enumerate(marginals_list):
        keep = (x_dim, y_dim)
        integrate_out = tuple(d for d in range(dim) if d not in keep)
        remaining = tuple(d for d in range(dim) if d not in integrate_out)

        x_range, y_range = _square_ranges(
            (problem.plot_region().low[x_dim].item(), problem.plot_region().high[x_dim].item()),
            (problem.plot_region().low[y_dim].item(), problem.plot_region().high[y_dim].item()),
        )
        x_lin = np.linspace(x_range[0], x_range[1], n_points)
        y_lin = np.linspace(y_range[0], y_range[1], n_points)
        X, Y = np.meshgrid(x_lin, y_lin)

        col_map = {x_dim: X.ravel(), y_dim: Y.ravel()}
        xy = np.stack([col_map[d] for d in remaining], axis=1)

        mc_row = 2 * m_idx
        belief_row = 2 * m_idx + 1
        pair_label = (
            f"{problem.system.state_label(x_dim)}-{problem.system.state_label(y_dim)}"
        )

        for t in range(n_slices):
            ax_mc = axes[mc_row, t]
            ax_b = axes[belief_row, t]
            samples = traj_data[t]
            if samples.shape[0] > 0:
                ax_mc.scatter(
                    samples[:, x_dim].detach().cpu().numpy(),
                    samples[:, y_dim].detach().cpu().numpy(),
                    **scatter_kwargs,
                )
            ax_mc.set_xlim(*x_range)
            ax_mc.set_ylim(*y_range)
            ax_mc.set_aspect("equal")

            belief = beliefs[t]
            dtype, device = belief.dtype_device()
            with torch.no_grad():
                belief.eval()
                density = belief.marginal_density(
                    torch.tensor(xy, dtype=dtype, device=device),
                    integrate_out,
                )
                Z = density.detach().cpu().numpy().reshape(X.shape)

            ax_b.contourf(X, Y, Z, levels=contour_levels)
            ax_b.contour(X, Y, Z, levels=contour_levels, colors="white", linewidths=0.5)
            ax_b.set_xlim(*x_range)
            ax_b.set_ylim(*y_range)
            ax_b.set_aspect("equal")

            _draw_boxes(
                ax_mc, obstacles, x_dim, y_dim,
                edgecolor="crimson", linewidth=1.0, linestyle="--",
            )
            _draw_boxes(
                ax_b, obstacles, x_dim, y_dim,
                edgecolor="crimson", linewidth=1.0, linestyle="--",
            )
            _draw_boxes(
                ax_mc, goal, x_dim, y_dim,
                edgecolor="limegreen", linewidth=1.5, linestyle="-",
            )
            _draw_boxes(
                ax_b, goal, x_dim, y_dim,
                edgecolor="limegreen", linewidth=1.5, linestyle="-",
            )

            if t == 0:
                ax_mc.set_ylabel(f"{pair_label}\nMC (free)")
                ax_b.set_ylabel(f"{pair_label}\nbelief (set complement)")
            if m_idx == 0:
                if reach_belief is not None and reach_mc is not None:
                    ax_mc.set_title(
                        f"t={t}\n"
                        f"P_reach belief={reach_belief[t]:.3f}\n"
                        f"P_reach MC={reach_mc[t]:.3f}"
                    )
                else:
                    ax_mc.set_title(f"t={t} (n={samples.shape[0]})")
            if m_idx == n_marginals - 1:
                ax_b.set_xlabel(problem.system.state_label(x_dim))
            ax_mc.set_xticks([])
            if t > 0:
                ax_mc.set_yticks([])
                ax_b.set_yticks([])

    fig.tight_layout()
    return fig, axes


def plot_reach_avoid_comparison(
    reach_belief: torch.Tensor | list[float],
    reach_mc: torch.Tensor | list[float],
    *,
    out_path: Path,
    title: str,
):
    """Incremental and cumulative reach-avoid probability: belief vs MC."""
    rb = torch.as_tensor(reach_belief, dtype=torch.float64).detach().cpu()
    rm = torch.as_tensor(reach_mc, dtype=torch.float64).detach().cpu()
    t = torch.arange(rb.numel())
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6), squeeze=False)

    ax = axes[0, 0]
    ax.plot(t.numpy(), rb.numpy(), "o-", label="belief", color="C0")
    ax.plot(t.numpy(), rm.numpy(), "s--", label="MC", color="C1")
    ax.set_xlabel("t")
    ax.set_ylabel("first-hit P(goal)")
    ax.set_title("Per-timestep")
    ax.grid(True, alpha=0.3)
    ax.legend()

    ax = axes[0, 1]
    ax.plot(t.numpy(), torch.cumsum(rb, 0).numpy(), "o-", label="belief", color="C0")
    ax.plot(t.numpy(), torch.cumsum(rm, 0).numpy(), "s--", label="MC", color="C1")
    ax.set_xlabel("t")
    ax.set_ylabel("cumulative P(reach-avoid)")
    ax.set_title("Cumulative")
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=plot_dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved reach-avoid comparison to {out_path}")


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
    wrap = SeparableAffineTransform(
        dim,
        torch.tensor(cfg.get("transform_scale", [1.0] * dim), dtype=dtype, device=device),
        torch.tensor(cfg.get("transform_shift", [0.0] * dim), dtype=dtype, device=device),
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
    return problem_name, problem, belief, model, dtype


def main():
    torch.manual_seed(seed)
    device = torch.device("cuda" if use_gpu and torch.cuda.is_available() else "cpu")

    ckpt_path = _resolve_checkpoint_path()
    print(f"Loading model package from {ckpt_path}")
    pkg = load_model_package(ckpt_path, map_location=device)
    problem_name, problem, belief, tran_model, dtype = _build_and_load(pkg, device)

    system = problem.system
    action_features = system.control_dim()
    n_timesteps_prop = problem.n_timesteps

    obstacles = problem.obstacles
    goal = problem.goal
    safe_set = problem.safe_set
    if safe_set is None:
        raise ValueError(f"Problem {problem_name!r} does not define a safe_set")
    n_obstacle_boxes = obstacles.low.shape[0] if obstacles.is_batched else 1

    # Freeze all density-model parameters before absorbing norm constant.
    for parameter in belief.parameters():
        parameter.requires_grad_(False)
    for parameter in tran_model.parameters():
        parameter.requires_grad_(False)
    tran_model.eval()
    wrap = tran_model.transform
    inner = tran_model.base_density
    inner.eval()
    with torch.no_grad():
        init_model = belief.absorb_norm_constant().eval()
        init_latent = _affine_linear_ff(init_model, wrap).eval()

    obstacles_dev = Hyperrectangle(
        obstacles.low.to(device=device, dtype=dtype),
        obstacles.high.to(device=device, dtype=dtype),
    )
    goal_dev = Hyperrectangle(
        goal.low.to(device=device, dtype=dtype),
        goal.high.to(device=device, dtype=dtype),
    )
    safe_set_dev = Hyperrectangle(
        safe_set.low.to(device=device, dtype=dtype),
        safe_set.high.to(device=device, dtype=dtype),
    )
    forbidden_dev = obstacles_dev.union(goal_dev)
    obstacles_z = wrap.forward_box(obstacles_dev)
    goal_z = wrap.forward_box(goal_dev)
    safe_set_z = wrap.forward_box(safe_set_dev)
    forbidden_z = wrap.forward_box(forbidden_dev)

    action_limits = Hyperrectangle(
        problem.control_limits.low.to(device=device, dtype=dtype),
        problem.control_limits.high.to(device=device, dtype=dtype),
    )

    controller = TrainableController.random_init(
        action_features=action_features,
        timesteps=n_timesteps_prop,
        mean=0.0,
        std=ctrl_init_std,
        action_feature_limits=action_limits,
    ).to(device=device, dtype=dtype)

    assert all(not p.requires_grad for p in tran_model.parameters())
    assert all(not p.requires_grad for p in init_model.parameters())
    assert any(p.requires_grad for p in controller.parameters())

    print(
        f"Training open-loop controller on {problem_name} "
        f"(horizon={n_timesteps_prop}, epochs={ctrl_epochs}, lr={ctrl_lr})"
    )
    ctrl_opt = torch.optim.Adam(controller.parameters(), lr=ctrl_lr)
    best_pra = None
    best_ctrl_state = None
    for epoch in range(ctrl_epochs):
        ctrl_opt.zero_grad()
        pra = probability_of_reach_avoid_safe(
            init_latent, inner, controller, obstacles_z, goal_z, safe_set_z
        )
        loss_ctrl = -pra
        loss_ctrl.backward()
        ctrl_opt.step()
        pra_val = float(pra.detach().cpu())
        if best_pra is None or pra_val > best_pra:
            best_pra = pra_val
            best_ctrl_state = {
                k: v.detach().clone() for k, v in controller.state_dict().items()
            }
        if epoch % 10 == 0 or epoch == ctrl_epochs - 1:
            print(f"  epoch {epoch:3d}: P_reach-avoid={pra_val:.6f}")

    if best_ctrl_state is not None:
        controller.load_state_dict(best_ctrl_state)
    print(f"Best controller P_reach-avoid (belief)={best_pra:.6f}")
    print(
        "controls=\n"
        + "\n".join(
            f"  t={t}: {controller(t).detach().cpu().numpy()}"
            for t in range(controller.n_timesteps())
        )
    )

    # --- Evaluate / visualize under the trained controller ---
    def _ctrl_k(k, ctrl=controller):
        return ctrl(k).detach().cpu()

    with torch.no_grad():
        reach_belief = reach_avoid_safe_probabilities(
            init_latent, inner, controller, obstacles_z, goal_z, safe_set_z
        ).detach().cpu()

        belief_seq_z = [init_latent]
        for t in range(n_timesteps_prop):
            belief_seq_z.append(
                inner.propagate_set_difference(
                    belief_seq_z[-1],
                    controller(t),
                    wrap.forward_box(safe_set_dev),
                    wrap.forward_box(forbidden_dev),
                )
            )
        belief_seq = [_affine_linear_ff(b, wrap, inverse=True).eval() for b in belief_seq_z]

    reach_mc = problem.test_reach_avoid_safe_probabilities(_ctrl_k).cpu()
    traj_free = [
        x.to(dtype=dtype)
        for x in sample_trajectories_without_collisions(
            system,
            problem.initial_state_sampler,
            obstacles.union(goal),
            n_timesteps=n_timesteps_prop,
            n_trajectories=problem.n_trajectories_test,
            controller=_ctrl_k,
        )
    ]

    print("Reach-avoid probabilities (incremental first-hit goal mass):")
    for t in range(n_timesteps_prop + 1):
        print(
            f"  t={t}: belief={float(reach_belief[t]):.6f}  "
            f"MC={float(reach_mc[t]):.6f}"
        )
    print(
        f"Total P_reach-avoid: belief={float(reach_belief.sum()):.6f}  "
        f"MC={float(reach_mc.sum()):.6f}"
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    cum_belief = torch.cumsum(reach_belief, 0).tolist()
    cum_mc = torch.cumsum(reach_mc, 0).tolist()

    marg_path = output_dir / f"{problem_name}_lrff_gd_reach_avoid_marginals.png"
    fig, _ = plot_marginal_mc_vs_belief(
        problem,
        belief_seq,
        traj_free,
        obstacles=obstacles,
        goal=goal,
        reach_belief=cum_belief,
        reach_mc=cum_mc,
        n_points=plot_grid_points,
        contour_levels=plot_contour_levels,
        scatter_kwargs={"s": 1, "alpha": 0.5},
    )
    fig.suptitle(
        f"{problem_name} — NeuralBeliefLRFF GD reach-avoid set-complement "
        f"(goal ∪ obstacles)\n"
        f"n_obstacles={n_obstacle_boxes}, P_ra belief={float(reach_belief.sum()):.3f}, "
        f"MC={float(reach_mc.sum()):.3f}",
        y=1.04,
    )
    fig.savefig(marg_path, dpi=plot_dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved marginal comparison plot to {marg_path}")

    plot_reach_avoid_comparison(
        reach_belief,
        reach_mc,
        out_path=output_dir / f"{problem_name}_lrff_gd_reach_avoid_probs.png",
        title=(
            f"{problem_name} — reach-avoid probabilities "
            f"(belief vs MC under GD-trained controller)"
        ),
    )


if __name__ == "__main__":
    main()
