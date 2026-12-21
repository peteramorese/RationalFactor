"""Train an initial LinearFF belief and a selected belief-conditioned RFF.

Run from the repository root:

    PYTHONPATH=src python scripts/experiments/neural_rff/train_bc_model.py [config]

Hyperparameters come from a JSON file in ``configs/``. Its ``architecture``
field selects ``neural_belief_lrff`` (default) or ``attention_lrff``; the model
factory builds the matching encoder and transition model. Pass a config name
on the command line, or change ``config_name`` below.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader, TensorDataset

from motion_planning.architectures import build_belief_model
from motion_planning.train import train_neural_belief_lrff
from normalizing_flow.composite_model import CompositeConditionalModel
from normalizing_flow.transforms import SeparableAffineTransform
from rational_factor.models.basis_functions import SeparableGaussianBasis
from rational_factor.models.factor_forms import LinearFF
import rational_factor.models.loss as loss
from rational_factor.models.parameters import PositiveParameters, param_group_iter
from rational_factor.models.train import Trainer
from rational_factor.systems.problems import OPEN_LOOP_OBSERVABLE_PROBLEMS
from rational_factor.tools.checkpoint import save_model_package
from rational_factor.tools.misc import init_gaussian_basis_params_gmm


SCRIPT_DIR = Path(__file__).resolve().parent
CONFIG_DIR = SCRIPT_DIR / "configs"
config_name = "kinematic_unicycle"

REQUIRED_CONFIG_KEYS = (
    "problem_name",
    "run_name",
    "seed",
    "use_gpu",
    "dtype",
    "output_dir",
    "plot_dpi",
    "horizon",
    "n_g_basis",
    "n_psi_basis",
    "encoding_dim",
    "encoder_hidden_features",
    "encoder_hidden_layers",
    "model_hidden_features",
    "model_hidden_layers",
    "model_min_std",
    "center_psi_on_belief_mean",
    "init_epochs",
    "init_batch_size",
    "init_coeff_iterations",
    "init_lr_coeffs",
    "init_basis_iterations",
    "init_lr_basis",
    "n_epochs",
    "n_rollouts",
    "resample_every",
    "prune_epsilon",
    "curriculum_fraction",
    "weight_decay",
    "cosine_lr",
    "flow_epochs",
    "batch_size",
    "learning_rate",
    "flow_layers",
    "flow_hidden_features",
    "weight_batch_size",
    "reweight_every",
    "transform",
    "trainable_transform",
)


def resolve_config_path(name_or_path: str | Path) -> Path:
    path = Path(name_or_path)
    if path.is_file():
        return path.resolve()
    candidate = CONFIG_DIR / path.name
    if candidate.suffix != ".json":
        candidate = candidate.with_suffix(".json")
    if candidate.is_file():
        return candidate.resolve()
    raise FileNotFoundError(f"LRFF config not found: {name_or_path}")


def load_config(name_or_path: str | Path) -> dict:
    path = resolve_config_path(name_or_path)
    with path.open() as handle:
        cfg = json.load(handle)
    missing = [key for key in REQUIRED_CONFIG_KEYS if key not in cfg]
    if missing:
        raise KeyError(f"{path.name} is missing keys: {missing}")
    if cfg["n_g_basis"] != cfg["n_psi_basis"]:
        raise ValueError(f"{path.name}: n_g_basis and n_psi_basis must be equal")
    if cfg["transform"] != "separable_affine":
        raise ValueError(f"{path.name}: only separable_affine transforms are supported")
    if cfg["problem_name"] not in OPEN_LOOP_OBSERVABLE_PROBLEMS:
        raise KeyError(f"{path.name}: unknown problem {cfg['problem_name']!r}")
    cfg.setdefault("architecture", "neural_belief_lrff")
    if cfg["architecture"] not in ("neural_belief_lrff", "attention_lrff"):
        raise ValueError(f"{path.name}: unknown architecture {cfg['architecture']!r}")
    if cfg["architecture"] == "neural_belief_lrff":
        missing = [key for key in ("encoder_mean_scale", "encoder_cov_scale") if key not in cfg]
        if missing:
            raise KeyError(f"{path.name} is missing moment encoder keys: {missing}")
    cfg["config_path"] = str(path)
    return cfg


def list_config_paths(config_dir: Path = CONFIG_DIR) -> list[Path]:
    paths = sorted(config_dir.glob("*.json"))
    if not paths:
        raise FileNotFoundError(f"No JSON configs found in {config_dir}")
    return paths


def train_from_config(cfg: dict) -> Path:
    """Train and save ``train_bc_model-<run_name>.pt`` from a loaded config."""
    torch.manual_seed(cfg["seed"])
    use_gpu = bool(cfg["use_gpu"])
    device = torch.device("cuda" if use_gpu and torch.cuda.is_available() else "cpu")
    dtype = getattr(torch, cfg["dtype"])
    problem_name = cfg["problem_name"]
    problem = OPEN_LOOP_OBSERVABLE_PROBLEMS[problem_name]
    system = problem.system
    dim = system.dim()
    action_dim = system.control_dim()

    x0 = problem.train_initial_state_data().to(dtype=dtype)
    if cfg.get("max_initial_samples") is not None:
        x0 = x0[:cfg["max_initial_samples"]]
    x0_dataloader = DataLoader(
        TensorDataset(x0),
        batch_size=cfg["init_batch_size"],
        shuffle=True,
        pin_memory=use_gpu,
    )

    phi_means, phi_stds = init_gaussian_basis_params_gmm(
        x0, dim, cfg["n_g_basis"], epsilon=0.0, exact_stds=True, device=device,
    )
    phi_basis = SeparableGaussianBasis(mean_params=phi_means, std_params=phi_stds, coeffs=None)
    g_coeffs = PositiveParameters.random_init(
        shape=(1, cfg["n_g_basis"]), mean=1.0, std=1.0, epsilon=1e-3
    ).to(device=device, dtype=dtype)
    h0_coeffs = PositiveParameters.random_init(
        shape=(1, cfg["n_psi_basis"]), mean=1.0, std=1.0, epsilon=1e-3
    ).to(device=device, dtype=dtype)
    belief = LinearFF(
        g_coeffs,
        phi_basis,
        h0_coeffs,
        phi_basis,
        numerical_tolerance=problem.numerical_tolerance,
        renormalize_h=True,
    ).to(device)

    print(
        f"Training initial belief | problem={problem_name} "
        f"run={cfg['run_name']} n_basis={cfg['n_g_basis']}"
    )
    initial_trainer = Trainer(belief, device=device)
    initial_trainer.add_dataset(x0_dataloader, "initial")
    initial_trainer.add_optimizer(
        torch.optim.Adam(param_group_iter((g_coeffs, h0_coeffs)), lr=cfg["init_lr_coeffs"]),
        "coeffs",
        n_iterations=cfg["init_coeff_iterations"],
    )
    initial_trainer.add_optimizer(
        torch.optim.Adam(param_group_iter((phi_means, phi_stds)), lr=cfg["init_lr_basis"]),
        "basis",
        n_iterations=cfg["init_basis_iterations"],
    )
    initial_trainer.add_loss_function(loss.mle_loss, "mle", "initial")
    belief, best_loss_init, training_time_init = initial_trainer.train(
        epochs=cfg["init_epochs"],
        use_best="mle",
        verbose=True,
    )
    if belief is None:
        raise RuntimeError("No stable initial-density checkpoint was found.")
    print(f"Initial belief loss: {best_loss_init:.4f}, time: {training_time_init:.2f}s\n")

    for parameter in belief.parameters():
        parameter.requires_grad_(False)

    raw_transitions = problem.train_state_transition_data()
    u, x, xp = [a.to(device=device, dtype=dtype) for a in raw_transitions]
    if cfg.get("max_transition_samples") is not None:
        count = cfg["max_transition_samples"]
        u, x, xp = u[:count], x[:count], xp[:count]
    wrap = SeparableAffineTransform.identity(
        dim, trainable=bool(cfg["trainable_transform"]), dtype=dtype, device=device
    )
    model = CompositeConditionalModel(
        build_belief_model(cfg, dim, action_dim),
        context_features=dim,
        transform=wrap,
        transform_conditioner=True,
    ).to(device=device, dtype=dtype)

    print(f"Training on {len(x)} state-control transitions; device={device}")
    result = train_neural_belief_lrff(
        belief, model, (u, x, xp), cfg["horizon"],
        epochs=cfg["n_epochs"], batch_size=cfg["batch_size"],
        learning_rate=cfg["learning_rate"],
        weight_decay=cfg["weight_decay"], cosine_lr=cfg["cosine_lr"],
        curriculum_fraction=cfg["curriculum_fraction"],
        n_rollouts=cfg["n_rollouts"], resample_every=cfg["resample_every"],
        prune_epsilon=cfg["prune_epsilon"],
        reweight_every=cfg["reweight_every"],
        flow_epochs=cfg["flow_epochs"], flow_batch_size=cfg["batch_size"],
        flow_layers=cfg["flow_layers"],
        flow_hidden_features=cfg["flow_hidden_features"],
        weight_batch_size=cfg["weight_batch_size"],
        weight_min_std=cfg.get("weight_min_std"),
        verbose=True,
    )

    peak_mem_gb = None
    if device.type == "cuda":
        peak_mem_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
        print(f"Peak GPU memory allocated: {peak_mem_gb:.2f} GiB")

    saved_config = dict(cfg)
    saved_config.update({
        "transform": "separable_affine",
        "trainable_transform": bool(result.model.transform.trainable),
        "transform_scale": result.model.transform.scale.detach().cpu().tolist(),
        "transform_shift": result.model.transform.shift.detach().cpu().tolist(),
        "encoder_min_std": cfg.get("encoder_min_std"),
        "weight_min_std": cfg.get("weight_min_std"),
        "config_path": cfg.get("config_path"),
        "notes": cfg.get("notes", ""),
    })
    checkpoint_path = save_model_package(
        __file__,
        problem=problem_name,
        modules={
            "belief": belief,
            "model": result.model,
            "input_density": result.input_density,
        },
        config=saved_config,
        extra={
            "best_loss_init": best_loss_init,
            "losses": result.losses,
            "flow_losses": result.flow_losses,
            "pooled_effective_sample_sizes": result.pooled_effective_sample_sizes,
            "peak_mem_gb": peak_mem_gb,
        },
        name=cfg["run_name"],
    )
    print(f"Saved model package to {checkpoint_path}")

    output_dir = Path(cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(result.losses, label="Conditional NLL (SGD epoch estimate)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Conditional NLL")
    ax.legend()
    fig.tight_layout()
    loss_path = output_dir / f"{cfg['run_name']}_training_loss.png"
    fig.savefig(loss_path, dpi=cfg["plot_dpi"])
    plt.close(fig)
    print(f"Saved {loss_path}")
    return checkpoint_path


def main():
    import sys

    cfg = load_config(sys.argv[1] if len(sys.argv) > 1 else config_name)
    print(f"Loaded config {cfg['config_path']}")
    train_from_config(cfg)


if __name__ == "__main__":
    main()
