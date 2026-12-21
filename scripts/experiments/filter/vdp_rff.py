"""Train and visualize an analytically normalized RFF van der Pol filter.

Run: python scripts/experiments/filter/vdp_rff.py --output figures/vdp_rff.png
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader, TensorDataset

from rational_factor.models.basis_functions import SeparableGaussianBasis
from rational_factor.models.filter_factor_forms import Linear2FF, LinearR2FF, LinearRF
from rational_factor.models.parameters import PositiveParameters, TrainableParameters
from rational_factor.models.loss import conditional_mle_loss, mle_loss
from rational_factor.models.train import Trainer
from rational_factor.systems.base import simulate
from rational_factor.systems.problems import PARTIALLY_OBSERVABLE_PROBLEMS
from rational_factor.tools.propagate import propagate_and_update
from rational_factor.tools.visualization import plot_belief


def gaussian_basis(data: torch.Tensor, n_basis: int, std: float, device: torch.device, min_std: float = 0.01):
    centers = data[torch.randperm(len(data))[:n_basis]].T[None].to(device)
    widths = torch.full_like(centers, std).clamp(min_std)
    return SeparableGaussianBasis(
        TrainableParameters.from_values(centers),
        PositiveParameters.from_values(widths, epsilon=min_std),
    )


def positive(shape, device):
    return PositiveParameters.from_values(torch.ones(shape, device=device))


def fit(model, loader, epochs: int, learning_rate: float, device: torch.device,
        label: str, conditional: bool):
    trainer = Trainer(model, device=device)
    trainer.add_dataset(loader, label)
    for group, parameters in (("basis", model.basis_params()),
                              ("weights", model.weight_params())):
        trainable = [p for p in parameters if p.requires_grad]
        if trainable:
            trainer.add_optimizer(torch.optim.Adam(trainable, lr=learning_rate), group)
    trainer.add_loss_function(conditional_mle_loss if conditional else mle_loss,
                              "mle", label)
    trained, best_loss, elapsed = trainer.train(epochs=epochs, use_best="mle")
    if trained is None:
        raise RuntimeError(f"No stable {label} checkpoint was found")
    print(f"{label}: best NLL {best_loss:.4f}, training time {elapsed:.2f}s")
    return trained


def freeze(module):
    for parameter in module.parameters():
        parameter.requires_grad_(False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--basis", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--min-std", type=float, default=0.1)
    parser.add_argument("--output", type=Path, default=Path("figures/filter/vdp_rff.png"))
    args = parser.parse_args()
    if args.basis < 1:
        parser.error("basis count must be at least 1")

    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    problem = PARTIALLY_OBSERVABLE_PROBLEMS["van_der_pol"]
    system = problem.system

    x_obs, o_data = problem.train_obs_data()
    x_prev, x_next = problem.train_state_transition_data()
    x_initial = problem.train_initial_state_data()
    if min(len(x_obs), len(x_prev), len(x_initial)) < args.basis:
        parser.error("dataset sizes must be at least the basis count")

    xi = gaussian_basis(x_obs, args.basis, 1.0, device)
    zeta = gaussian_basis(o_data, args.basis, 0.7, device, args.min_std)
    d = positive((1, args.basis), device)
    E = positive((1, args.basis, args.basis), device)
    observation = LinearRF(d, xi, zeta, E).to(device)
    obs_loader = DataLoader(TensorDataset(o_data, x_obs), batch_size=args.batch_size, shuffle=True)
    print(f"Fitting observation model with {args.epochs} epochs and learning rate {args.learning_rate}")
    observation = fit(observation, obs_loader, args.epochs, args.learning_rate,
                      device, "observation", conditional=True)
    freeze(observation)

    phi = gaussian_basis(x_prev, args.basis, 1.0, device, args.min_std)
    psi = gaussian_basis(x_next, args.basis, 1.0, device, args.min_std)
    a = positive((1, args.basis), device)
    B = positive((1, args.basis, args.basis), device)
    transition = LinearR2FF.from_rf(observation, a, phi, psi, B).to(device)
    transition_loader = DataLoader(TensorDataset(x_next, x_prev), batch_size=args.batch_size, shuffle=True)
    print(f"Fitting transition model with {args.epochs} epochs and learning rate {args.learning_rate}")
    transition = fit(transition, transition_loader, args.epochs, args.learning_rate,
                     device, "transition", conditional=True)
    freeze(transition)

    psi0 = gaussian_basis(x_initial, args.basis, 0.7, device, args.min_std)
    c = positive((1, args.basis), device)
    initial = Linear2FF.from_r2ff(transition, psi0, c).to(device)
    initial_loader = DataLoader(TensorDataset(x_initial), batch_size=args.batch_size, shuffle=True)
    print(f"Fitting initial model with {args.epochs} epochs and learning rate {args.learning_rate}")
    initial = fit(initial, initial_loader, args.epochs, args.learning_rate,
                  device, "initial", conditional=False)

    true_states, observations = simulate(system, problem.initial_state_sampler, args.steps, device=device)
    with torch.no_grad():
        priors, posteriors = propagate_and_update(initial, transition, observation, list(observations))
        fig, axes = plt.subplots(args.steps + 1, 2, figsize=(9, 3 * (args.steps + 1)), squeeze=False)
        for step in range(args.steps + 1):
            if step:
                plot_belief(axes[step, 0], priors[step - 1], (-5, 5), (-5, 5), n_points=70)
                axes[step, 0].set_title(f"Prior, step {step}")
            else:
                axes[step, 0].axis("off")
            plot_belief(axes[step, 1], posteriors[step], (-5, 5), (-5, 5), n_points=70)
            axes[step, 1].set_title(f"Posterior, step {step}")
            for ax in axes[step]:
                if step or ax is axes[step, 1]:
                    ax.scatter(*true_states[step].cpu(), color="red", s=18)
        fig.tight_layout()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.output, dpi=150)
        plt.close(fig)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
