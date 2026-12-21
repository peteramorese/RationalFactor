"""One-step and sequential filtering helpers."""

import torch

from rational_factor.models.density_model import DensityModel, MarkovTransitionModel, ObservationModel


def propagate(belief: DensityModel, transition_model: MarkovTransitionModel) -> DensityModel:
    return transition_model.propagate(belief)


def update(belief: DensityModel, observation_model: ObservationModel,
           observation: torch.Tensor) -> DensityModel:
    if hasattr(observation_model, "conditional_density_model"):
        observation_model = observation_model.conditional_density_model
    return observation_model.update(belief, observation)


def propagate_and_update(belief: DensityModel, transition_model: MarkovTransitionModel,
                         observation_model: ObservationModel,
                         observations: list[torch.Tensor | None]):
    """Return priors at times 1..T and posteriors at times 0..T."""
    priors, posteriors = [], [belief]
    for observation in observations:
        prior = transition_model.propagate(posteriors[-1])
        posterior = prior if observation is None else update(prior, observation_model, observation)
        priors.append(prior)
        posteriors.append(posterior)
    return priors, posteriors
