"""Train an initial LinearFF belief and a belief-conditioned controlled RFF, then compare belief rollout to MC.

Run from the repository root:

    PYTHONPATH=src python scripts/experiments/neural_rff/lrff_test.py

Edit the experiment settings at the start of this file to change the run.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader, TensorDataset

from motion_planning.mdp import NeuralBeliefLRFF
from motion_planning.train import train_neural_belief_lrff
from rational_factor.models.basis_functions import SeparableGaussianBasis
from rational_factor.models.belief_encoders import MomentEncoder
from rational_factor.models.factor_forms import LinearFF
import rational_factor.models.loss as loss
from rational_factor.models.parameters import PositiveParameters, param_group_iter
from rational_factor.models.train import Trainer
from rational_factor.systems.problems import OPEN_LOOP_OBSERVABLE_PROBLEMS
from rational_factor.tools.checkpoint import save_model_package
from rational_factor.tools.misc import init_gaussian_basis_params_gmm


# ---------------------------------------------------------------------------
# Experiment settings (edit these values instead of passing command-line args)
# ---------------------------------------------------------------------------
problem_name = "kinematic_unicycle"
seed = 13
use_gpu = torch.cuda.is_available()
dtype = torch.float64
output_dir = Path("figures/neural_rff")

# Training rollout horizon
horizon = 15

# Belief encoder and conditional RFF
n_g_basis = 50
n_psi_basis = 50
encoding_dim = 8
encoder_hidden_features = 64
encoder_hidden_layers = 2
encoder_mean_scale = 3.0
encoder_cov_scale = 2.0
model_hidden_features = 64
model_hidden_layers = 2
model_min_std = 0.15
center_psi_on_belief_mean = True

# Initial belief training
init_epochs = 40
init_batch_size = 256
init_coeff_iterations = 10
init_lr_coeffs = 1e-2
init_basis_iterations = 2
init_lr_basis = 1e-3

# Transition training and input-density flow
n_epochs = 100
n_rollouts = 4
resample_every = 1
prune_epsilon = 1e-3
curriculum_fraction = 0.9
weight_decay = 1e-3
cosine_lr = True
flow_epochs = 30
batch_size = 1024
learning_rate = 6e-3
flow_layers = 3
flow_hidden_features = 32

# Plotting
plot_dpi = 170


def main():
    torch.manual_seed(seed)
    device = torch.device("cuda" if use_gpu and torch.cuda.is_available() else "cpu")
    problem = OPEN_LOOP_OBSERVABLE_PROBLEMS[problem_name]
    system = problem.system
    dim = system.dim()
    action_dim = system.control_dim()
    state_labels = [system.state_label(i) for i in range(dim)]

    # Train initial belief LinearFF from initial state data.
    x0 = problem.train_initial_state_data().to(dtype=dtype)
    x0_dataloader = DataLoader(
        TensorDataset(x0), batch_size=init_batch_size, shuffle=True, pin_memory=use_gpu
    )

    phi_means, phi_stds = init_gaussian_basis_params_gmm(
        x0, dim, n_g_basis, epsilon=0.0, exact_stds=True, device=device,
    )
    phi_basis = SeparableGaussianBasis(mean_params=phi_means, std_params=phi_stds, coeffs=None)

    g_coeffs = PositiveParameters.random_init(
        shape=(1, n_g_basis), mean=1.0, std=1.0, epsilon=1e-3
    ).to(device=device, dtype=dtype)
    h0_coeffs = PositiveParameters.random_init(
        shape=(1, n_psi_basis), mean=1.0, std=1.0, epsilon=1e-3
    ).to(device=device, dtype=dtype)

    belief = LinearFF(
        g_coeffs,
        phi_basis,
        h0_coeffs,
        phi_basis,
        numerical_tolerance=problem.numerical_tolerance,
        renormalize_h=True,
    ).to(device)

    print("Training initial belief")
    initial_trainer = Trainer(belief, device=device)
    initial_trainer.add_dataset(x0_dataloader, "initial")
    initial_trainer.add_optimizer(
        torch.optim.Adam(param_group_iter((g_coeffs, h0_coeffs)), lr=init_lr_coeffs),
        "coeffs",
        n_iterations=init_coeff_iterations,
    )
    initial_trainer.add_optimizer(
        torch.optim.Adam(
            param_group_iter((phi_means, phi_stds)),
            lr=init_lr_basis,
        ),
        "basis",
        n_iterations=init_basis_iterations,
    )
    initial_trainer.add_loss_function(loss.mle_loss, "mle", "initial")
    belief, best_loss_init, training_time_init = initial_trainer.train(
        epochs=init_epochs,
        use_best="mle",
        verbose=True,
    )
    if belief is None:
        raise SystemExit("No stable initial-density checkpoint was found.")
    print(f"Initial belief loss: {best_loss_init:.4f}, time: {training_time_init:.2f}s\n")

    for parameter in belief.parameters():
        parameter.requires_grad_(False)

    raw_transitions = problem.train_state_transition_data()
    u, x, xp = [a.to(device=device, dtype=dtype) for a in raw_transitions]
    encoder = MomentEncoder(
        dim=dim,
        encoding_dim=encoding_dim,
        mean_scale=encoder_mean_scale,
        cov_scale=encoder_cov_scale,
        hidden_features=encoder_hidden_features,
        num_hidden_layers=encoder_hidden_layers,
    )
    model = NeuralBeliefLRFF(
        features=dim,
        action_features=action_dim,
        encoder=encoder,
        n_g_basis=n_g_basis,
        n_psi_basis=n_psi_basis,
        hidden_features=model_hidden_features,
        num_hidden_layers=model_hidden_layers,
        min_std=model_min_std,
        center_psi_on_belief_mean=center_psi_on_belief_mean,
    ).to(device=device, dtype=dtype)

    print(f"Training on {len(x)} state-control transitions; device={device}")
    result = train_neural_belief_lrff(
        belief, model, (u, x, xp), horizon,
        epochs=n_epochs, batch_size=batch_size, learning_rate=learning_rate,
        weight_decay=weight_decay, cosine_lr=cosine_lr,
        curriculum_fraction=curriculum_fraction,
        n_rollouts=n_rollouts, resample_every=resample_every,
        prune_epsilon=prune_epsilon,
        flow_epochs=flow_epochs, flow_batch_size=batch_size,
        flow_layers=flow_layers, flow_hidden_features=flow_hidden_features,
        verbose=True,
    )

    checkpoint_path = save_model_package(
        __file__,
        problem=problem_name,
        modules={
            "belief": belief,
            "model": result.model,
            "input_density": result.input_density,
        },
        config={
            "seed": seed,
            "dtype": str(dtype).replace("torch.", ""),
            "horizon": horizon,
            "n_g_basis": n_g_basis,
            "n_psi_basis": n_psi_basis,
            "encoding_dim": encoding_dim,
            "encoder_hidden_features": encoder_hidden_features,
            "encoder_hidden_layers": encoder_hidden_layers,
            "encoder_mean_scale": encoder_mean_scale,
            "encoder_cov_scale": encoder_cov_scale,
            "model_hidden_features": model_hidden_features,
            "model_hidden_layers": model_hidden_layers,
            "model_min_std": model_min_std,
            "center_psi_on_belief_mean": center_psi_on_belief_mean,
            "flow_layers": flow_layers,
            "flow_hidden_features": flow_hidden_features,
        },
        extra={
            "best_loss_init": best_loss_init,
            "losses": result.losses,
            "flow_losses": result.flow_losses,
        },
    )
    print(f"Saved model package to {checkpoint_path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(result.losses, label="Conditional NLL (SGD epoch estimate)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Conditional NLL")
    ax.legend()
    fig.tight_layout()
    loss_path = output_dir / f"{problem_name}_training_loss.png"
    fig.savefig(loss_path, dpi=plot_dpi)
    plt.close(fig)
    print(f"Saved {loss_path}")


if __name__ == "__main__":
    main()
