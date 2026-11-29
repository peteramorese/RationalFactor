from __future__ import annotations

import torch

from .controller import TrainableController
from .mdp import MarkovDecisionProcess
from rational_factor.models.density_model import DensityModel
from rational_factor.tools.set import Hyperrectangle


def _mass(value) -> torch.Tensor:
    """Reduce ``integrate`` outputs (scalar or per-box tensor) to one mass."""
    if not torch.is_tensor(value):
        return torch.as_tensor(value)
    return value.reshape(-1).sum()


def probability_of_collision(
    init_belief: DensityModel,
    mdp: MarkovDecisionProcess,
    controller: TrainableController,
    obstacles: Hyperrectangle,
) -> torch.Tensor:
    """Obstacle mass remaining after set-complement propagation under ``controller``."""
    belief = init_belief
    for t in range(controller.n_timesteps()):
        belief = mdp.propagate_set_complement(belief, controller(t), obstacles)
    return _mass(belief.integrate(obstacles))


def reach_avoid_probabilities(
    init_belief: DensityModel,
    mdp: MarkovDecisionProcess,
    controller: TrainableController,
    obstacles: Hyperrectangle,
    goal: Hyperrectangle,
) -> torch.Tensor:
    """Per-timestep first-hit goal mass under reach-avoid absorbing semantics.

    At ``t = 0`` this is ``init_belief`` mass on ``goal``. For each later step
    ``t -> t + 1``, ``propagate_set_complement`` propagates only the mass
    outside ``goal ∪ obstacles`` at time ``t``, and the first-hit goal mass at
    ``t + 1`` is the resulting belief's integral over ``goal``.
    Length is ``controller.n_timesteps() + 1``.
    """
    forbidden = obstacles.union(goal)
    probs = [_mass(init_belief.integrate(goal))]
    belief = init_belief
    for t in range(controller.n_timesteps()):
        u = controller(t)
        belief = mdp.propagate_set_complement(belief, u, forbidden)
        probs.append(_mass(belief.integrate(goal)))
    return torch.stack(probs)


def probability_of_reach_avoid(
    init_belief: DensityModel,
    mdp: MarkovDecisionProcess,
    controller: TrainableController,
    obstacles: Hyperrectangle,
    goal: Hyperrectangle,
) -> torch.Tensor:
    """Total reach-avoid probability (sum of per-timestep first-hit goal masses)."""
    return reach_avoid_probabilities(
        init_belief, mdp, controller, obstacles, goal
    ).sum()


def reach_avoid_safe_probabilities(
    init_belief: DensityModel,
    mdp: MarkovDecisionProcess,
    controller: TrainableController,
    obstacles: Hyperrectangle,
    goal: Hyperrectangle,
    safe_set: Hyperrectangle,
) -> torch.Tensor:
    """Per-timestep first-hit goal mass under reach-avoid with a safe-set constraint.

    Same absorbing semantics as ``reach_avoid_probabilities``, except mass is
    also required to stay within ``safe_set`` at every step: at each step
    ``t -> t + 1``, only mass inside ``safe_set \\ (obstacles ∪ goal)`` is
    propagated, and the first-hit goal mass is the integral over
    ``goal ∩ safe_set``. Length is ``controller.n_timesteps() + 1``.
    """
    forbidden = obstacles.union(goal)
    safe_goal = goal.intersection(safe_set)
    probs = [_mass(init_belief.integrate(safe_goal))]
    belief = init_belief
    for t in range(controller.n_timesteps()):
        u = controller(t)
        belief = mdp.propagate_set_difference(belief, u, safe_set, forbidden)
        probs.append(_mass(belief.integrate(safe_goal)))
    return torch.stack(probs)


def probability_of_reach_avoid_safe(
    init_belief: DensityModel,
    mdp: MarkovDecisionProcess,
    controller: TrainableController,
    obstacles: Hyperrectangle,
    goal: Hyperrectangle,
    safe_set: Hyperrectangle,
) -> torch.Tensor:
    """Total reach-avoid probability while staying within ``safe_set``."""
    return reach_avoid_safe_probabilities(
        init_belief, mdp, controller, obstacles, goal, safe_set
    ).sum()
