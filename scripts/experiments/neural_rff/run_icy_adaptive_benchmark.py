"""Adaptive icy-road-car NeuralBeliefLRFF benchmark.

Each experiment is packaged under ``benchmark_data/neural_rff/icy_road_car/<run>/``
with its JSON config, figures, and numerical metrics. After every completed run
the next hyperparameters are chosen from the results collected so far.

Run from the repository root:

    PYTHONPATH=src python scripts/experiments/neural_rff/run_icy_adaptive_benchmark.py
"""

from __future__ import annotations

import json
import sys
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from train_bc_model import load_config
from rational_factor.tools.checkpoint import load_model_package
from run_lrff_benchmark import (
    RESULTS_DIR,
    _ckpt_path,
    eval_config,
    package_experiment,
    train_config,
    write_summary,
)


MAX_EXPERIMENTS = 5
MAX_EPOCHS = 28
MAX_ROLLOUTS = 8
MAX_BASIS = 200
SUMMARY_PATH = RESULTS_DIR / "icy_road_car" / "SUMMARY.md"
RESULTS_PATH = RESULTS_DIR / "icy_road_car" / "results.json"

DEFAULT_WEIGHT_MIN_STD = [0.8, 2.5, 0.2, 1.0, 0.45, 0.25]
ENCODER_CLAMP_PRESETS: tuple[tuple[str, list[float] | None], ...] = (
    ("none", None),
    ("sm", [0.25, 0.5, 0.08, 0.35, 0.15, 0.10]),
    ("md", [0.45, 1.0, 0.12, 0.55, 0.25, 0.15]),
    ("lg", [0.70, 1.8, 0.18, 0.80, 0.40, 0.22]),
)
_CLAMP_BY_NAME = dict(ENCODER_CLAMP_PRESETS)


def _clamp_label(cfg: dict) -> str:
    val = cfg.get("encoder_min_std")
    if val is None:
        return "none"
    for name, preset in ENCODER_CLAMP_PRESETS:
        if preset == val:
            return name
    return str(val)


def _finalize(cfg: dict) -> dict:
    cfg["problem_name"] = "icy_road_car"
    cfg["trainable_transform"] = True
    cfg["transform"] = "separable_affine"
    cfg["dtype"] = "float32"
    cfg.setdefault("weight_min_std", list(DEFAULT_WEIGHT_MIN_STD))
    cfg["min_effective_samples"] = 4.0 if cfg.get("weight_min_std") is not None else 1.0
    cfg["curriculum_fraction"] = 0.0
    cfg["prune_epsilon"] = 0.0
    cfg["n_psi_basis"] = cfg["n_g_basis"]
    cfg["output_dir"] = str(RESULTS_DIR / "icy_road_car" / cfg["run_name"] / "figures")
    return cfg


def base_config() -> dict:
    cfg = load_config("icy_road_car")
    cfg.update({
        "run_name": "icy_e1_b120_enc24_r6_c_md",
        "notes": (
            "Baseline with widened road (7.5m), importance-weight std clamping "
            "(weight_min_std for higher t=0 ESS), and medium encoder_min_std clamp: "
            "120 basis, encoder dim 24 / hidden 128, 6 rollouts, 16 epochs, batch 256, "
            "lr 0.002, min_std 0.10."
        ),
        "n_g_basis": 120,
        "n_psi_basis": 120,
        "encoding_dim": 24,
        "encoder_hidden_features": 128,
        "model_hidden_features": 128,
        "encoder_min_std": list(_CLAMP_BY_NAME["md"]),
        "weight_min_std": list(DEFAULT_WEIGHT_MIN_STD),
        "n_epochs": 16,
        "n_rollouts": 6,
        "batch_size": 256,
        "weight_batch_size": 512,
        "init_epochs": 50,
        "flow_epochs": 40,
        "learning_rate": 0.002,
        "model_min_std": 0.10,
    })
    return _finalize(cfg)


def _ok(results: list[dict]) -> list[dict]:
    return [r for r in results if r.get("status") == "ok" and "quality_score" in r]


def _losses(row: dict) -> list[float]:
    losses = row.get("losses")
    if isinstance(losses, list) and losses:
        return [float(v) for v in losses]
    train = row.get("train") or {}
    losses = train.get("losses")
    if isinstance(losses, list) and losses:
        return [float(v) for v in losses]
    return []


def _still_improving(row: dict) -> bool:
    roll = row.get("rollout_plan_h") or {}
    avg_ll = roll.get("avg_ll")
    late_ll = roll.get("late_avg_ll")
    if isinstance(avg_ll, (int, float)) and avg_ll < -8.0:
        return True
    if isinstance(late_ll, (int, float)) and late_ll < -12.0:
        return True
    losses = _losses(row)
    if len(losses) < 4:
        return True
    # Ignore the first epoch: its on-policy beliefs come from the untrained model.
    early = sum(losses[1:4]) / min(3, len(losses) - 1)
    late = sum(losses[-3:]) / 3.0
    return late < early - 0.15


def _diverged(row: dict) -> bool:
    """On-policy conditional NLL is not comparable across icy epochs.

    After the first update the propagated beliefs change, and the training NLL
    can rise even while held-out rollout likelihood improves. Judge divergence
    from the held-out rollout likelihood instead.
    """
    roll = row.get("rollout_plan_h") or {}
    avg_ll = roll.get("avg_ll")
    return isinstance(avg_ll, (int, float)) and avg_ll < -80.0


def choose_next_config(results: list[dict], attempted: set[str]) -> dict | None:
    """Pick the next icy-car hyperparameters from completed results."""
    last = results[-1]
    n = len(results) + 1
    done = _ok(results)

    if not done:
        cfg = deepcopy(last.get("config") or base_config())
        err = str(last.get("error", "")).lower()
        if "out of memory" in err:
            cfg["batch_size"] = max(64, int(cfg["batch_size"] * 0.5))
            cfg["weight_batch_size"] = max(256, int(cfg["weight_batch_size"] * 0.5))
            cfg["run_name"] = f"icy_e{n}_oom_b{cfg['batch_size']}"
            cfg["notes"] = "Retry after OOM with a smaller batch size."
        elif "effective sample size" in err:
            cfg["min_effective_samples"] = 1.0
            cfg["curriculum_fraction"] = 0.0
            cfg["n_rollouts"] = max(4, int(cfg.get("n_rollouts", 4)))
            cfg["run_name"] = f"icy_e{n}_ess_retry"
            cfg["notes"] = (
                "Previous run aborted on ESS. Keep min ESS at 1 and train the full "
                "horizon so later on-policy beliefs remain usable."
            )
        elif "finite" in err or "non-finite" in err or "nan" in err:
            cfg["learning_rate"] = max(5e-4, float(cfg.get("learning_rate", 0.002)) * 0.5)
            cfg["model_min_std"] = max(float(cfg.get("model_min_std", 0.08)), 0.12)
            cfg["run_name"] = f"icy_e{n}_stable_lr"
            cfg["notes"] = (
                "Previous run produced non-finite importance weights. Retry with a "
                "lower learning rate and a larger minimum transition std."
            )
        else:
            cfg["batch_size"] = min(256, int(cfg.get("batch_size", 256)))
            cfg["run_name"] = f"icy_e{n}_retry"
            cfg["notes"] = "Retry the first capacity recipe after a failed run."
        return _finalize(cfg)

    best = max(done, key=lambda r: r["quality_score"])
    cfg = deepcopy(best["config"])
    peak = last.get("peak_mem_gb") or 0.0

    if last.get("status") == "failed" and "out of memory" in str(last.get("error", "")).lower():
        cfg["batch_size"] = max(64, int(cfg["batch_size"] * 0.5))
        cfg["weight_batch_size"] = max(256, int(cfg["weight_batch_size"] * 0.5))
        cfg["run_name"] = f"icy_e{n}_oom_b{cfg['batch_size']}"
        cfg["notes"] = "Retry the best successful recipe after OOM with a smaller batch."
    elif last.get("status") != "ok":
        err = str(last.get("error", "")).lower()
        if "finite" in err or "nan" in err:
            cfg["learning_rate"] = max(5e-4, float(cfg.get("learning_rate", 0.002)) * 0.5)
            cfg["model_min_std"] = max(float(cfg.get("model_min_std", 0.08)), 0.12)
            cfg["run_name"] = f"icy_e{n}_stable_lr"
            cfg["notes"] = (
                "The last run produced non-finite importance weights. Retry the best "
                "recipe with a lower learning rate and a larger minimum std."
            )
        else:
            cfg["run_name"] = f"icy_e{n}_retry"
            cfg["notes"] = "Retry the best successful recipe after a failed run."
    else:
        roll = last["rollout_plan_h"]
        pra = last["planner"]
        avg_ll = roll["avg_ll"]
        late_ll = roll["late_avg_ll"]
        gap = pra["abs_gap"]
        mc = pra["mc_total"]
        belief = pra["belief_total"]

        tried_clamps = {_clamp_label(r.get("config") or {}) for r in done}

        if _diverged(last):
            cfg["learning_rate"] = max(1e-3, float(cfg["learning_rate"]) * 0.5)
            cfg["n_epochs"] = min(MAX_EPOCHS, max(int(cfg["n_epochs"]), 16))
            cfg["notes"] = (
                "Held-out rollout likelihood stayed very poor. Retry the best capacity "
                "recipe with a lower learning rate."
            )
        elif "sm" not in tried_clamps:
            cfg["encoder_min_std"] = list(_CLAMP_BY_NAME["sm"])
            cfg["notes"] = (
                "Benchmark smaller encoder_min_std clamp ('sm') at the best capacity "
                "to measure how encoder clamp size affects rollout LL and planning."
            )
        elif "lg" not in tried_clamps and (avg_ll < -4.0 or gap > 0.08):
            cfg["encoder_min_std"] = list(_CLAMP_BY_NAME["lg"])
            cfg["notes"] = (
                "Benchmark larger encoder_min_std clamp ('lg') at the best capacity "
                "to test whether stronger belief smoothing improves late-step accuracy."
            )
        elif "none" not in tried_clamps and len(done) == 2:
            cfg["encoder_min_std"] = None
            cfg["notes"] = (
                "Benchmark unclamped encoder ('none') with weight_min_std still active "
                "to isolate the effect of encoder clamping."
            )
        elif avg_ll < -6.0 or late_ll < -10.0 or mc < 0.05:
            cfg["n_g_basis"] = min(MAX_BASIS, int(cfg["n_g_basis"] + 40))
            cfg["encoding_dim"] = min(32, int(cfg["encoding_dim"] + 8))
            cfg["encoder_hidden_features"] = min(192, int(cfg["encoder_hidden_features"] + 32))
            cfg["model_hidden_features"] = min(192, int(cfg["model_hidden_features"] + 32))
            cfg["n_rollouts"] = min(MAX_ROLLOUTS, max(6, int(cfg["n_rollouts"])))
            cfg["n_epochs"] = min(MAX_EPOCHS, max(16, int(cfg["n_epochs"])))
            cfg["batch_size"] = 192 if cfg["n_g_basis"] >= 160 else 256
            cfg["learning_rate"] = min(float(cfg["learning_rate"]), 0.002)
            cfg["notes"] = (
                "Held-out rollout LL or MC success is still poor. Keep the best "
                "encoder clamp size, increase basis count and belief-encoder "
                "input/hidden size, and keep the stable learning rate."
            )
        elif _still_improving(last) and int(cfg["n_epochs"]) < MAX_EPOCHS and (
            late_ll < avg_ll - 1.0 or mc < 0.12 or gap > 0.10
        ):
            cfg["n_epochs"] = min(MAX_EPOCHS, int(cfg["n_epochs"] + 8))
            cfg["n_rollouts"] = min(MAX_ROLLOUTS, int(cfg["n_rollouts"] + 2))
            cfg["notes"] = (
                "The last run was still improving and planning/LL quality is limited. "
                "Keep the same capacity and add epochs plus on-policy rollouts."
            )
        elif late_ll < avg_ll - 1.5 or mc < 0.08 or gap > 0.12:
            cfg["n_g_basis"] = min(MAX_BASIS, int(cfg["n_g_basis"] + 40))
            cfg["encoding_dim"] = min(32, int(cfg["encoding_dim"] + 8))
            cfg["encoder_hidden_features"] = min(192, int(cfg["encoder_hidden_features"] + 32))
            cfg["model_hidden_features"] = min(192, int(cfg["model_hidden_features"] + 32))
            cfg["n_rollouts"] = min(MAX_ROLLOUTS, int(cfg["n_rollouts"] + 2))
            cfg["n_epochs"] = min(MAX_EPOCHS, int(cfg["n_epochs"] + 4))
            cfg["batch_size"] = 192 if cfg["n_g_basis"] >= 160 else 256
            cfg["notes"] = (
                "Accuracy is still limited (late LL, MC success, or belief-MC gap). "
                "Increase basis/encoder capacity, rollouts, and epochs; keep a small batch."
            )
        elif belief > mc + 0.08:
            cfg["n_rollouts"] = min(MAX_ROLLOUTS, int(cfg["n_rollouts"] + 2))
            cfg["n_epochs"] = min(MAX_EPOCHS, int(cfg["n_epochs"] + 6))
            cfg["notes"] = (
                "Planner is optimistic versus MC. Add on-policy rollouts and epochs "
                "so later beliefs stay calibrated."
            )
        elif peak < 4.0 and cfg["n_g_basis"] < 180:
            cfg["n_g_basis"] = min(180, int(cfg["n_g_basis"] + 40))
            cfg["encoding_dim"] = min(32, int(cfg["encoding_dim"] + 8))
            cfg["encoder_hidden_features"] = min(192, int(cfg["encoder_hidden_features"] + 32))
            cfg["model_hidden_features"] = min(192, int(cfg["model_hidden_features"] + 32))
            cfg["batch_size"] = 192 if cfg["n_g_basis"] >= 150 else 256
            cfg["n_epochs"] = min(MAX_EPOCHS, max(16, int(cfg["n_epochs"])))
            cfg["notes"] = (
                "The last model is usable and GPU headroom remains. Try a larger "
                "basis and encoder with a smaller batch."
            )
        else:
            cfg["n_rollouts"] = min(MAX_ROLLOUTS, int(cfg["n_rollouts"] + 2))
            cfg["n_epochs"] = min(MAX_EPOCHS, int(cfg["n_epochs"] + 6))
            cfg["learning_rate"] = max(2e-3, float(cfg["learning_rate"]) * 0.75)
            cfg["notes"] = "Refine the best recipe with more training and a lower learning rate."

        cfg["run_name"] = (
            f"icy_e{n}_b{cfg['n_g_basis']}_enc{cfg['encoding_dim']}"
            f"_r{cfg['n_rollouts']}_c_{_clamp_label(cfg)}"
        )

    if cfg["run_name"] in attempted:
        cfg["run_name"] = f"{cfg['run_name']}_alt"
    return _finalize(cfg)


def write_icy_summary(results: list[dict]) -> None:
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "results": results,
    }
    RESULTS_PATH.write_text(json.dumps(payload, indent=2, default=str))
    write_summary(results, RESULTS_PATH)

    ok = _ok(results)
    lines = [
        "# Icy road car NeuralBeliefLRFF benchmark",
        "",
        "Adaptive sweep on a 6GB GTX 980 Ti. Each experiment folder contains",
        "`config.json`, `results.json`, and `figures/`.",
        "",
        "| run | basis | enc | enc_h | model_h | clamp | rollouts | epochs | batch | avg_ll | P_MC | gap | peak GiB | quality |",
        "|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        cfg = r.get("config") or {}
        clamp_s = _clamp_label(cfg)
        peak = r.get("peak_mem_gb")
        peak_s = f"{peak:.2f}" if isinstance(peak, (int, float)) else ""
        if r.get("status") != "ok" or "planner" not in r:
            lines.append(
                f"| {r.get('name')} | {cfg.get('n_g_basis','')} | {cfg.get('encoding_dim','')} | "
                f"{cfg.get('encoder_hidden_features','')} | {cfg.get('model_hidden_features','')} | "
                f"{clamp_s} | {cfg.get('n_rollouts','')} | {cfg.get('n_epochs','')} | {cfg.get('batch_size','')} | "
                f" |  |  | {peak_s} | {r.get('status')} |"
            )
            continue
        pra = r["planner"]
        lines.append(
            f"| {r['name']} | {cfg['n_g_basis']} | {cfg['encoding_dim']} | "
            f"{cfg['encoder_hidden_features']} | {cfg['model_hidden_features']} | "
            f"{clamp_s} | {cfg['n_rollouts']} | {cfg['n_epochs']} | {cfg['batch_size']} | "
            f"{r['rollout_plan_h']['avg_ll']:.3f} | {pra['mc_total']:.3f} | {pra['abs_gap']:.3f} | "
            f"{peak_s} | {r['quality_score']:.3f} |"
        )

    lines.extend(["", "## What worked and what changed the next run", ""])
    if not results:
        lines.append("No experiments have finished yet.")
    else:
        for i, r in enumerate(results):
            cfg = r.get("config") or {}
            lines.append(f"### {r.get('name')}")
            lines.append(f"- Notes: {cfg.get('notes', '')}")
            if r.get("status") != "ok":
                lines.append(f"- Status: {r.get('status')} ({r.get('error', 'n/a')})")
            else:
                pra = r["planner"]
                lines.append(
                    f"- avg LL={r['rollout_plan_h']['avg_ll']:.3f}, "
                    f"late LL={r['rollout_plan_h']['late_avg_ll']:.3f}, "
                    f"P_belief={pra['belief_total']:.3f}, P_MC={pra['mc_total']:.3f}, "
                    f"|gap|={pra['abs_gap']:.3f}, quality={r['quality_score']:.3f}"
                )
            if i + 1 < len(results):
                nxt = results[i + 1].get("config") or {}
                lines.append(f"- Next choice: `{nxt.get('run_name')}` — {nxt.get('notes', '')}")
            lines.append("")
        if ok:
            best = max(ok, key=lambda r: r["quality_score"])
            lines.extend([
                "## Current best",
                "",
                f"`{best['name']}` with quality={best['quality_score']:.3f}, "
                f"P_MC={best['planner']['mc_total']:.3f}, "
                f"avg LL={best['rollout_plan_h']['avg_ll']:.3f}.",
                "",
            ])
        lines.extend([
            "## Performance drivers observed so far",
            "",
            "- The start belief is much tighter than the road-wide offline dataset, so",
            "  initial importance ESS is near 1. Training needs `min_effective_samples=1`",
            "  and a full horizon; a 1-step curriculum plus the default ESS floor of 8 aborts.",
            "- After one propagation step, ESS recovers to hundreds, so later beliefs are usable.",
            "- Float32 with 120 basis functions fits easily in 6GB even at batch 1024; smaller",
            "  batches are reserved for larger basis/encoder settings.",
            "- Each SGD step scores every on-policy belief from the rollouts, so a 6-rollout",
            "  horizon-15 epoch takes about 30 minutes. Larger batches barely reduce wall time.",
            "  The sweep therefore uses 16-28 epochs and then spends extra budget on basis,",
            "  encoder size, rollouts, or more epochs only when the last run was still improving.",
            "- Training conditional NLL can rise after epoch 1 because the on-policy beliefs change.",
            "  A one-epoch check still improved held-out rollout LL from about -141 to about -34,",
            "  so later runs are chosen from held-out LL and planner metrics, not from that NLL.",
            "- lr 0.004 with 6 rollouts became unstable: epoch 7 NLL jumped to 30 and epoch 8",
            "  hit non-finite importance weights. Later runs use a lower LR, a slightly larger",
            "  min std, and clamp trainable affine scales away from zero.",
            "",
        ])
    SUMMARY_PATH.write_text("\n".join(lines) + "\n")
    print(f"Wrote {SUMMARY_PATH}")


def _load_finished(run_name: str) -> dict | None:
    path = RESULTS_DIR / "icy_road_car" / run_name / "results.json"
    if not path.exists():
        return None
    row = json.loads(path.read_text())
    if row.get("status") == "ok" and "quality_score" in row:
        return row
    return None


def _load_prior_failures() -> list[dict]:
    rows = []
    root = RESULTS_DIR / "icy_road_car"
    if not root.exists():
        return rows
    for path in sorted(root.glob("*/results.json")):
        row = json.loads(path.read_text())
        if row.get("status") != "ok":
            rows.append(row)
    return rows


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results: list[dict] = _load_prior_failures()
    attempted: set[str] = {r.get("name") for r in results if r.get("name")}
    cfg = base_config()

    for exp_idx in range(MAX_EXPERIMENTS):
        if cfg is None:
            break
        attempted.add(cfg["run_name"])
        print(f"\n===== experiment {exp_idx + 1}/{MAX_EXPERIMENTS}: {cfg['run_name']} =====")
        print(cfg.get("notes", ""))
        Path(cfg["output_dir"]).mkdir(parents=True, exist_ok=True)
        exp_dir = RESULTS_DIR / "icy_road_car" / cfg["run_name"]
        exp_dir.mkdir(parents=True, exist_ok=True)
        (exp_dir / "config.json").write_text(json.dumps(cfg, indent=2))

        finished = _load_finished(cfg["run_name"])
        if finished is not None:
            print(f"[resume] using packaged results for {cfg['run_name']}")
            results.append(finished)
            write_icy_summary(results)
            if exp_idx + 1 < MAX_EXPERIMENTS:
                cfg = choose_next_config(results, attempted)
            continue

        train_row = train_config(cfg)
        if train_row.get("status") not in ("ok", "skipped"):
            row = {
                "name": cfg["run_name"],
                "status": "failed",
                "error": train_row.get("error", "training failed"),
                "config": cfg,
                "train": train_row,
                "elapsed_s": train_row.get("elapsed_s"),
            }
            package_experiment(cfg, row, train_row)
            results.append(row)
            write_icy_summary(results)
            if exp_idx + 1 < MAX_EXPERIMENTS:
                cfg = choose_next_config(results, attempted)
            continue
        row = eval_config(cfg, _ckpt_path(cfg["run_name"]))
        row["train"] = train_row
        ckpt = _ckpt_path(cfg["run_name"])
        if ckpt.exists():
            extra = (load_model_package(ckpt, map_location="cpu").get("extra") or {})
            if extra.get("losses"):
                row["losses"] = [float(v) for v in extra["losses"]]
                train_row["losses"] = row["losses"]
        if train_row.get("elapsed_s") is not None:
            row["elapsed_s"] = train_row["elapsed_s"]
        package_experiment(cfg, row, train_row)
        results.append(row)
        write_icy_summary(results)

        if exp_idx + 1 < MAX_EXPERIMENTS:
            cfg = choose_next_config(results, attempted)
            if cfg is not None:
                print(f"Next experiment: {cfg['run_name']} | {cfg.get('notes')}")

    write_icy_summary(results)


if __name__ == "__main__":
    main()
