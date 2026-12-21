"""Build belief-conditioned transition architectures from saved config context."""

from __future__ import annotations

from collections.abc import Mapping

from rational_factor.models.belief_encoders import (
    BasisAttentionEncoder,
    BeliefTokenizer,
    MomentEncoder,
)

from .attention_lrff import AttentionBeliefLRFF
from .neural_belief_lrff import NeuralBeliefLRFF


ARCHITECTURES = ("neural_belief_lrff", "attention_lrff")


def build_belief_model(config: Mapping, features: int, action_features: int):
    """Construct the selected model and its encoder from a training config.

    Missing ``architecture`` selects the historical moment-encoded model so
    existing checkpoints can still be reconstructed.
    """
    architecture = config.get("architecture", "neural_belief_lrff")
    if architecture not in ARCHITECTURES:
        raise ValueError(f"unknown architecture {architecture!r}; choose from {ARCHITECTURES}")
    encoder_args = dict(
        dim=features,
        encoding_dim=config["encoding_dim"],
        hidden_features=config["encoder_hidden_features"],
        num_hidden_layers=config["encoder_hidden_layers"],
    )
    model_args = dict(
        features=features,
        action_features=action_features,
        n_g_basis=config["n_g_basis"],
        n_psi_basis=config["n_psi_basis"],
        hidden_features=config["model_hidden_features"],
        num_hidden_layers=config["model_hidden_layers"],
        min_std=config["model_min_std"],
        center_psi_on_belief_mean=config["center_psi_on_belief_mean"],
    )
    if architecture == "neural_belief_lrff":
        encoder = MomentEncoder(
            **encoder_args,
            mean_scale=config["encoder_mean_scale"],
            cov_scale=config["encoder_cov_scale"],
            min_std=config.get("encoder_min_std"),
        )
        return NeuralBeliefLRFF(encoder=encoder, **model_args)

    tokenizer = BeliefTokenizer(
        basis_param_dim=2 * features,
        embedding_dim=config.get("token_embedding_dim", 64),
        basis_axis=-1,
        hidden_features=config.get("token_hidden_features", config["encoder_hidden_features"]),
        num_hidden_layers=config.get("token_hidden_layers", config["encoder_hidden_layers"]),
    )
    encoder = BasisAttentionEncoder(
        tokenizer=tokenizer,
        num_heads=config.get("attention_num_heads", 4),
        **encoder_args,
    )
    return AttentionBeliefLRFF(
        encoder=encoder,
        pair_hidden_features=config.get("pair_hidden_features"),
        pair_hidden_layers=config.get("pair_hidden_layers"),
        **model_args,
    )
