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
import numpy as np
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
n_test_rollouts = 3
horizon = 15

# Belief encoder and conditional RFF
n_g_basis = 80
n_psi_basis = 80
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
batch_size = 512
learning_rate = 3e-3
flow_layers = 3
flow_hidden_features = 32

# Plotting
plot_grid_points = 100
plot_contour_levels = 12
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

    # Sample multiple random control trajectories within problem.control_limits.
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
            for t, action in enumerate(test_actions):
                beliefs.append(model.propagate(beliefs[-1], action))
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

    fig2, ax2 = plt.subplots(figsize=(6, 3.5))
    ax2.plot(result.losses, label="Conditional NLL (SGD epoch estimate)")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Conditional NLL")
    ax2.legend()
    fig2.tight_layout()
    loss_path = output_dir / f"{problem_name}_training_loss.png"
    fig2.savefig(loss_path, dpi=plot_dpi)
    plt.close(fig2)

    per_step_ll = [sum(vals) / len(vals) for vals in rollout_lls]
    avg_ll = sum(per_step_ll) / len(per_step_ll)
    print(
        f"Test propagated avg LL (t=1..{horizon}, {n_test_rollouts} rollouts): "
        f"{avg_ll:.4f} | per step: {[round(v, 3) for v in per_step_ll]}"
    )
    print(f"Saved {', '.join(str(p) for p in plot_paths)} and {loss_path}")


if __name__ == "__main__":
    main()
