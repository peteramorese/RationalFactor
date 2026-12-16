"""Train and compare NeuralBeliefLRFF models from JSON configs.

Each file in ``configs/`` is a complete hyperparameter set. The runner trains
every selected config, evaluates rollout likelihood and planner/MC reach-avoid
metrics, and writes a ranked summary.

Run from the repository root:

    PYTHONPATH=src python scripts/experiments/neural_rff/run_lrff_benchmark.py

Edit the settings at the top of this file to choose the phase or restrict the
run to named configs. Checkpoints are written as ``lrff_model-<run_name>.pt``.
"""

from __future__ import annotations

import json
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from lrff_model import list_config_paths, load_config, train_from_config
from lrff_planner_gd import (
    _affine_linear_ff,
    _build_and_load as planner_build_and_load,
    plot_marginal_mc_vs_belief,
    plot_reach_avoid_comparison,
)
from motion_planning.controller import TrainableController
from motion_planning.objectives import (
    probability_of_reach_avoid_safe,
    reach_avoid_safe_probabilities,
)
from rational_factor.systems.base import sample_trajectories_without_collisions
from rational_factor.systems.problems import OPEN_LOOP_OBSERVABLE_PROBLEMS
from rational_factor.tools.checkpoint import load_model_package
from rational_factor.tools.set import Hyperrectangle
from test_rollouts import _build_and_load as rollout_build_and_load


# ---------------------------------------------------------------------------
# Benchmark settings
# ---------------------------------------------------------------------------
phase = "all"  # "train", "eval", or "all"
force_retrain = False
save_plots = True
# Empty means every JSON file in configs/. Names may omit the .json suffix.
config_names: list[str] = []
results_path = Path("benchmark_data/neural_rff/results.json")

ROOT = Path(__file__).resolve().parents[3]
RESULTS_DIR = ROOT / "benchmark_data" / "neural_rff"
MODELS_DIR = ROOT / "models" / "experiments" / "neural_rff"
LRFF_MODEL_SCRIPT = _SCRIPT_DIR / "lrff_model.py"


def _ckpt_path(run_name: str) -> Path:
    return MODELS_DIR / f"lrff_model-{run_name}.pt"


def _selected_configs() -> list[dict]:
    if config_names:
        return [load_config(name) for name in config_names]
    return [load_config(path) for path in list_config_paths()]


def evaluate_rollouts(
    ckpt_path: Path,
    *,
    horizon: int | None = None,
    n_test: int = 1200,
    n_test_rollouts: int = 3,
    seed: int = 13,
    figure_dir: Path | None = None,
) -> dict:
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pkg = load_model_package(ckpt_path, map_location=device)
    problem_name, problem, belief, model, dtype = rollout_build_and_load(pkg, device)
    system = problem.system
    action_dim = system.control_dim()
    H = int(horizon if horizon is not None else pkg["config"].get("horizon", problem.n_timesteps))

    low_u = problem.control_limits.low.to(device=device, dtype=dtype)
    high_u = problem.control_limits.high.to(device=device, dtype=dtype)
    rollout_lls = [[] for _ in range(H)]
    mc_init = problem.initial_state_sampler(n_test).to(device=device, dtype=dtype)

    for _ in range(n_test_rollouts):
        test_actions = low_u + torch.rand(H, action_dim, device=device, dtype=dtype) * (high_u - low_u)
        mc = mc_init.clone()
        beliefs = [belief]
        wrap = model.transform
        inner = model.base_density
        with torch.no_grad():
            for t, action in enumerate(test_actions):
                next_z = inner.propagate(_affine_linear_ff(beliefs[-1], wrap), action)
                beliefs.append(_affine_linear_ff(next_z, wrap, inverse=True))
                noise = system._v_dist.sample((n_test,)).to(device=device, dtype=dtype)
                mc = system.next_state(mc, action.expand(n_test, -1), noise)
                rollout_lls[t].append(beliefs[-1].log_density(mc).mean().item())

    per_step_ll = [sum(vals) / len(vals) for vals in rollout_lls]
    avg_ll = sum(per_step_ll) / len(per_step_ll)
    late_ll = sum(per_step_ll[H // 2 :]) / max(1, len(per_step_ll[H // 2 :]))
    result = {
        "problem": problem_name,
        "horizon": H,
        "avg_ll": avg_ll,
        "late_avg_ll": late_ll,
        "per_step_ll": per_step_ll,
        "n_test": n_test,
        "n_test_rollouts": n_test_rollouts,
    }
    print(
        f"[rollouts] {ckpt_path.name}: avg_ll={avg_ll:.4f} "
        f"late_ll={late_ll:.4f} per_step={[round(v, 3) for v in per_step_ll]}"
    )
    if save_plots and figure_dir is not None:
        figure_dir.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(6.2, 3.4))
        ax.plot(range(1, H + 1), per_step_ll, "o-")
        ax.set_xlabel("t")
        ax.set_ylabel("particle log-likelihood")
        ax.set_title(f"{ckpt_path.stem} rollout LL")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(figure_dir / "rollout_ll.png", dpi=160)
        plt.close(fig)
    return result


def evaluate_planner(
    ckpt_path: Path,
    *,
    ctrl_epochs: int = 50,
    ctrl_lr: float = 5e-1,
    ctrl_init_std: float = 0.1,
    n_restarts: int = 3,
    seed: int = 13,
    figure_dir: Path | None = None,
) -> dict:
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pkg = load_model_package(ckpt_path, map_location=device)
    problem_name, problem, belief, tran_model, dtype = planner_build_and_load(pkg, device)

    system = problem.system
    action_features = system.control_dim()
    n_timesteps_prop = problem.n_timesteps
    obstacles = problem.obstacles
    goal = problem.goal
    safe_set = problem.safe_set
    if safe_set is None:
        raise ValueError(f"Problem {problem_name!r} does not define a safe_set")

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
    action_limits = Hyperrectangle(
        problem.control_limits.low.to(device=device, dtype=dtype),
        problem.control_limits.high.to(device=device, dtype=dtype),
    )

    print(
        f"[planner] {ckpt_path.name}: optimizing controller "
        f"(H={n_timesteps_prop}, epochs={ctrl_epochs}, restarts={n_restarts})"
    )
    best_pra = None
    best_ctrl_state = None
    history: list[float] = []
    for restart in range(n_restarts):
        torch.manual_seed(seed + 17 * restart)
        controller = TrainableController.random_init(
            action_features=action_features,
            timesteps=n_timesteps_prop,
            mean=0.0,
            std=ctrl_init_std,
            action_feature_limits=action_limits,
        ).to(device=device, dtype=dtype)
        ctrl_opt = torch.optim.Adam(controller.parameters(), lr=ctrl_lr)
        for epoch in range(ctrl_epochs):
            ctrl_opt.zero_grad()
            pra = probability_of_reach_avoid_safe(
                init_latent, inner, controller, obstacles_z, goal_z, safe_set_z
            )
            (-pra).backward()
            ctrl_opt.step()
            pra_val = float(pra.detach().cpu())
            history.append(pra_val)
            if best_pra is None or pra_val > best_pra:
                best_pra = pra_val
                best_ctrl_state = {
                    k: v.detach().clone() for k, v in controller.state_dict().items()
                }
            if epoch % 10 == 0 or epoch == ctrl_epochs - 1:
                print(
                    f"  restart {restart} epoch {epoch:3d}: "
                    f"P_reach-avoid={pra_val:.6f}"
                )

    controller = TrainableController.random_init(
        action_features=action_features,
        timesteps=n_timesteps_prop,
        mean=0.0,
        std=ctrl_init_std,
        action_feature_limits=action_limits,
    ).to(device=device, dtype=dtype)
    if best_ctrl_state is not None:
        controller.load_state_dict(best_ctrl_state)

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

    belief_total = float(reach_belief.sum())
    mc_total = float(reach_mc.sum())
    abs_gap = abs(belief_total - mc_total)
    score = mc_total - abs_gap

    out_dir = figure_dir if figure_dir is not None else RESULTS_DIR / "planner" / ckpt_path.stem
    if save_plots:
        out_dir.mkdir(parents=True, exist_ok=True)
        cum_belief = torch.cumsum(reach_belief, 0).tolist()
        cum_mc = torch.cumsum(reach_mc, 0).tolist()
        n_obstacle_boxes = obstacles.low.shape[0] if obstacles.is_batched else 1
        if problem.plot_marginals_list:
            fig, _ = plot_marginal_mc_vs_belief(
                problem,
                belief_seq,
                traj_free,
                obstacles=obstacles,
                goal=goal,
                reach_belief=cum_belief,
                reach_mc=cum_mc,
                n_points=50,
                contour_levels=10,
                scatter_kwargs={"s": 1, "alpha": 0.5},
            )
            fig.suptitle(
                f"{problem_name} — {ckpt_path.stem}\n"
                f"n_obstacles={n_obstacle_boxes}, P_ra belief={belief_total:.3f}, "
                f"MC={mc_total:.3f}",
                y=1.04,
            )
            fig.savefig(out_dir / "reach_avoid_marginals.png", dpi=170, bbox_inches="tight")
            plt.close(fig)
        plot_reach_avoid_comparison(
            reach_belief,
            reach_mc,
            out_path=out_dir / "reach_avoid_probs.png",
            title=f"{problem_name} — {ckpt_path.stem} belief vs MC",
        )

    print(
        f"[planner] {ckpt_path.name}: belief={belief_total:.4f} MC={mc_total:.4f} "
        f"|gap|={abs_gap:.4f} score={score:.4f}"
    )
    return {
        "problem": problem_name,
        "n_timesteps": n_timesteps_prop,
        "best_belief_pra_during_opt": best_pra,
        "belief_total": belief_total,
        "mc_total": mc_total,
        "abs_gap": abs_gap,
        "score": score,
        "reach_belief": [float(x) for x in reach_belief],
        "reach_mc": [float(x) for x in reach_mc],
        "ctrl_history": history,
        "controls": [
            controller(t).detach().cpu().tolist() for t in range(controller.n_timesteps())
        ],
    }


def train_config(cfg: dict) -> dict:
    ckpt = _ckpt_path(cfg["run_name"])
    if ckpt.exists() and not force_retrain:
        print(f"[train] skip existing {ckpt.name}")
        return {"name": cfg["run_name"], "status": "skipped", "checkpoint": str(ckpt), "config": cfg}

    print(f"[train] starting {cfg['run_name']}: {cfg.get('notes') or cfg['problem_name']}")
    t0 = time.monotonic()
    try:
        path = train_from_config(cfg)
        elapsed = time.monotonic() - t0
        return {
            "name": cfg["run_name"],
            "status": "ok",
            "checkpoint": str(path),
            "elapsed_s": elapsed,
            "config": cfg,
        }
    except Exception as exc:
        elapsed = time.monotonic() - t0
        tb = traceback.format_exc()
        print(f"[train] FAILED {cfg['run_name']}: {exc}\n{tb}")
        return {
            "name": cfg["run_name"],
            "status": "failed",
            "error": str(exc),
            "traceback": tb,
            "elapsed_s": elapsed,
            "config": cfg,
        }


def experiment_dir(cfg: dict) -> Path:
    return RESULTS_DIR / cfg["problem_name"] / cfg["run_name"]


def package_experiment(cfg: dict, row: dict, train_row: dict | None = None) -> Path:
    exp_dir = experiment_dir(cfg)
    fig_dir = exp_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    (exp_dir / "config.json").write_text(json.dumps(cfg, indent=2, default=str))
    payload = dict(row)
    if train_row is not None:
        payload["train"] = train_row
    (exp_dir / "results.json").write_text(json.dumps(payload, indent=2, default=str))
    src_loss = Path(cfg["output_dir"]) / f"{cfg['run_name']}_training_loss.png"
    if src_loss.exists():
        (fig_dir / "training_loss.png").write_bytes(src_loss.read_bytes())
    ckpt = Path(row.get("checkpoint") or _ckpt_path(cfg["run_name"]))
    (exp_dir / "checkpoint.txt").write_text(str(ckpt) + "\n")
    return exp_dir


def eval_config(cfg: dict, ckpt_path: Path) -> dict:
    row: dict = {
        "name": cfg["run_name"],
        "checkpoint": str(ckpt_path),
        "config": cfg,
    }
    if not ckpt_path.exists():
        row["status"] = "missing"
        return row
    fig_dir = experiment_dir(cfg) / "figures"
    try:
        pkg = load_model_package(ckpt_path, map_location="cpu")
        train_horizon = int(pkg["config"].get("horizon", cfg["horizon"]))
        problem = OPEN_LOOP_OBSERVABLE_PROBLEMS[pkg["problem"]]
        plan_h = problem.n_timesteps
        row["rollout_train_h"] = evaluate_rollouts(
            ckpt_path, horizon=train_horizon, figure_dir=fig_dir
        )
        if plan_h != train_horizon:
            row["rollout_plan_h"] = evaluate_rollouts(ckpt_path, horizon=plan_h)
        else:
            row["rollout_plan_h"] = row["rollout_train_h"]
        row["planner"] = evaluate_planner(ckpt_path, figure_dir=fig_dir)
        pkg = load_model_package(ckpt_path, map_location="cpu")
        extra = pkg.get("extra") or {}
        row["peak_mem_gb"] = extra.get("peak_mem_gb")
        row["best_loss_init"] = extra.get("best_loss_init")
        if extra.get("losses"):
            row["final_conditional_nll"] = extra["losses"][-1]
        row["status"] = "ok"
        avg_ll = row["rollout_plan_h"]["avg_ll"]
        late_ll = row["rollout_plan_h"]["late_avg_ll"]
        pra = row["planner"]
        row["quality_score"] = (
            2.0 * pra["mc_total"]
            - 1.5 * pra["abs_gap"]
            + 0.05 * avg_ll
            + 0.05 * late_ll
        )
    except Exception as exc:
        row["status"] = "failed"
        row["error"] = str(exc)
        row["traceback"] = traceback.format_exc()
        print(f"[eval] FAILED {ckpt_path.name}: {exc}")
    return row


def write_summary(results: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "results": results,
    }
    path.write_text(json.dumps(payload, indent=2, default=str))

    lines = [
        "# LRFF benchmark summary",
        "",
        "| name | problem | status | avg_ll | late_ll | P_belief | P_MC | |gap| | quality |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    ranked = []
    for r in results:
        problem = (r.get("config") or {}).get("problem_name", "")
        if r.get("status") != "ok" or "planner" not in r:
            lines.append(
                f"| {r.get('name')} | {problem} | {r.get('status')} |  |  |  |  |  |  |"
            )
            continue
        roll = r["rollout_plan_h"]
        pra = r["planner"]
        q = r.get("quality_score", float("nan"))
        ranked.append((q, r["name"], problem))
        lines.append(
            f"| {r['name']} | {problem} | ok | {roll['avg_ll']:.3f} | {roll['late_avg_ll']:.3f} | "
            f"{pra['belief_total']:.3f} | {pra['mc_total']:.3f} | {pra['abs_gap']:.3f} | {q:.3f} |"
        )
    ranked.sort(reverse=True)
    if ranked:
        lines.extend(["", "## Ranking (higher quality_score is better)", ""])
        for i, (q, name, problem) in enumerate(ranked, 1):
            lines.append(f"{i}. `{name}` ({problem}) — quality={q:.3f}")
        by_problem: dict[str, list[tuple[float, str]]] = {}
        for q, name, problem in ranked:
            by_problem.setdefault(problem, []).append((q, name))
        lines.extend(["", "## Best config per problem", ""])
        for problem, rows in by_problem.items():
            q, name = rows[0]
            lines.append(f"- `{problem}`: `{name}` (quality={q:.3f})")
    path.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print(f"Wrote {path} and {path.with_suffix('.md')}")


def main():
    if phase not in ("train", "eval", "all"):
        raise ValueError("phase must be 'train', 'eval', or 'all'")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    configs = _selected_configs()
    print("Configs: " + ", ".join(cfg["run_name"] for cfg in configs))
    results: list[dict] = []

    if phase in ("train", "all"):
        for cfg in configs:
            results.append(train_config(cfg))
            write_summary(results, results_path)

    if phase in ("eval", "all"):
        eval_rows: list[dict] = []
        train_by_name = {r["name"]: r for r in results if "name" in r}
        for cfg in configs:
            row = eval_config(cfg, _ckpt_path(cfg["run_name"]))
            if cfg["run_name"] in train_by_name:
                row["train"] = train_by_name[cfg["run_name"]]
            package_experiment(cfg, row, train_by_name.get(cfg["run_name"]))
            eval_rows.append(row)
            write_summary(eval_rows, results_path)
        results = eval_rows

    ok = [r for r in results if r.get("status") == "ok" and "quality_score" in r]
    if ok:
        best = max(ok, key=lambda r: r["quality_score"])
        print(
            f"\nBest so far: {best['name']} "
            f"(quality={best['quality_score']:.3f}, "
            f"MC={best['planner']['mc_total']:.3f}, "
            f"gap={best['planner']['abs_gap']:.3f}, "
            f"avg_ll={best['rollout_plan_h']['avg_ll']:.3f})"
        )


if __name__ == "__main__":
    main()
