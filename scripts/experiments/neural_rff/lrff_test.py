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
from rational_factor.models.belief_encoders import EvaluationEncoder
from rational_factor.models.factor_forms import LinearFF
import rational_factor.models.loss as loss
from rational_factor.models.parameters import PositiveParameters, param_group_iter
from rational_factor.models.train import Trainer
from rational_factor.systems.problems import OPEN_LOOP_OBSERVABLE_PROBLEMS
from rational_factor.tools.misc import init_gaussian_basis_params_gmm


# ---------------------------------------------------------------------------
# Experiment settings (edit these values instead of passing command-line args)
# ---------------------------------------------------------------------------
problem_name = "kinematic_unicycle"
seed = 13
use_gpu = torch.cuda.is_available()
dtype = torch.float64
output_dir = Path("figures/neural_rff")

# Evaluation
n_test = 1200
horizon = 5

# Belief encoder and conditional RFF
n_g_basis = 20
n_psi_basis = 50
encoding_points = 8
encoding_dim = 12
encoder_hidden_features = 32
encoder_hidden_layers = 2
model_hidden_features = 48
model_hidden_layers = 2
model_min_std = 0.08

# Initial belief training
init_epochs = 100
init_batch_size = 256
init_coeff_iterations = 10
init_lr_coeffs = 1e-2
init_basis_iterations = 2
init_lr_basis = 1e-3

# Transition training and input-density flow
n_epochs = 100
flow_epochs = 100
batch_size = 128
learning_rate = 2e-3
flow_layers = 3
flow_hidden_features = 32

# Plotting
plot_grid_points = 450
plot_bins = 50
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
        x0, dim, n_g_basis, epsilon=0.0, device=device,
    )
    psi0_means, psi0_stds = init_gaussian_basis_params_gmm(
        x0, dim, n_psi_basis, epsilon=0.0, device=device,
    )
    phi_basis = SeparableGaussianBasis(mean_params=phi_means, std_params=phi_stds, coeffs=None)
    psi0_basis = SeparableGaussianBasis(mean_params=psi0_means, std_params=psi0_stds, coeffs=None)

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
        psi0_basis,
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
            param_group_iter((phi_means, phi_stds, psi0_means, psi0_stds)),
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

    u, x, xp = [
        a.to(device=device, dtype=dtype) for a in problem.train_state_transition_data()
    ]
    encoder = EvaluationEncoder(dim=dim, n_points=encoding_points, encoding_dim=encoding_dim,
                                hidden_features=encoder_hidden_features,
                                num_hidden_layers=encoder_hidden_layers)
    model = NeuralBeliefLRFF(
        features=dim, action_features=action_dim, encoder=encoder,
        n_g_basis=n_g_basis, n_psi_basis=n_psi_basis,
        hidden_features=model_hidden_features, num_hidden_layers=model_hidden_layers,
        min_std=model_min_std,
    ).to(device=device, dtype=dtype)

    print(f"Training on {len(x)} state-control transitions; device={device}")
    result = train_neural_belief_lrff(
        belief, model, (u, x, xp), horizon,
        epochs=n_epochs, batch_size=batch_size, learning_rate=learning_rate,
        flow_epochs=flow_epochs, flow_batch_size=batch_size,
        flow_layers=flow_layers, flow_hidden_features=flow_hidden_features,
        verbose=True,
    )

    # Fixed test controls within problem.control_limits; shared across all particles per step.
    low_u = float(problem.control_limits.low[0].item())
    high_u = float(problem.control_limits.high[0].item())
    test_actions = torch.linspace(low_u, high_u, horizon,
                                  device=device, dtype=dtype).unsqueeze(1)
    mc = problem.initial_state_sampler(n_test).to(device=device, dtype=dtype)
    beliefs = [belief]
    particles = [mc]
    with torch.no_grad():
        for action in test_actions:
            beliefs.append(model.propagate(beliefs[-1], action))
            noise = system._v_dist.sample((n_test,)).to(device=device, dtype=dtype)
            mc = system.next_state(mc, action.expand(n_test, -1), noise)
            particles.append(mc)

    output_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(dim, horizon + 1,
                             figsize=(4 * (horizon + 1), 3.0 * dim), squeeze=False)
    all_particles = torch.stack(particles)  # (horizon + 1, n_test, dim)
    stats = []
    for d_idx in range(dim):
        low = float(all_particles[:, :, d_idx].min().item()) - 0.5
        high = float(all_particles[:, :, d_idx].max().item()) + 0.5
        grid = torch.linspace(low, high, plot_grid_points, device=device, dtype=dtype)[:, None]
        marginal_dims = tuple(j for j in range(dim) if j != d_idx)
        for t in range(horizon + 1):
            ax = axes[d_idx, t]
            with torch.no_grad():
                pred_density = beliefs[t].marginal_density(
                    grid, marginal_dims=marginal_dims
                ).reshape(-1).cpu()
                pdf_grid = pred_density.to(device)
                pred_mean = torch.trapezoid((grid[:, 0] * pdf_grid), grid[:, 0]).item()
                truth_mean = particles[t][:, d_idx].mean().item()
            dx = grid[1, 0] - grid[0, 0]
            pred_cdf = torch.cat((pdf_grid.new_zeros(1),
                torch.cumsum(.5 * (pdf_grid[1:] + pdf_grid[:-1]) * dx, dim=0)))
            pred_cdf = pred_cdf / pred_cdf[-1].clamp_min(1e-12)
            sorted_mc = particles[t][:, d_idx].sort().values.contiguous()
            mc_cdf = torch.searchsorted(sorted_mc, grid[:, 0].contiguous(), right=True) / n_test
            w1 = torch.trapezoid((pred_cdf - mc_cdf).abs(), grid[:, 0]).item()
            ax.hist(particles[t][:, d_idx].cpu().reshape(-1), bins=plot_bins, density=True,
                    alpha=.4, label="True MC particles")
            ax.plot(grid.cpu().reshape(-1), pred_density, lw=1.8,
                    label="Learned belief")
            ax.set_xlim(low, high)
            ax.set_xlabel(state_labels[d_idx])
            ax.set_title(f"t={t}, W1={w1:.3f}, |mean err|={abs(pred_mean - truth_mean):.3f}")
            stats.append({"dim": state_labels[d_idx], "t": t,
                          "true_mean": truth_mean, "pred_mean": pred_mean, "W1_grid": w1})
            if t == 0:
                ax.set_ylabel(f"{state_labels[d_idx]} density")
                if d_idx == 0:
                    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    plot_path = output_dir / f"{problem_name}_belief_rollout_vs_mc.png"
    fig.savefig(plot_path, dpi=plot_dpi)
    plt.close(fig)

    fig2, ax2 = plt.subplots(figsize=(6, 3.5))
    ax2.plot(result.losses, label="Conditional NLL (SGD epoch estimate)")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Conditional NLL")
    ax2.legend()
    fig2.tight_layout()
    loss_path = output_dir / f"{problem_name}_training_loss.png"
    fig2.savefig(loss_path, dpi=plot_dpi)
    plt.close(fig2)

    print(f"Saved {plot_path} and {loss_path}")
    for row in stats:
        print(f"{row['dim']} t={row['t']}: MC mean {row['true_mean']:.3f}, "
              f"belief mean {row['pred_mean']:.3f}, grid W1 {row['W1_grid']:.3f}")


if __name__ == "__main__":
    main()
