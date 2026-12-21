"""Pairwise attention RFF integration tests."""

import pytest
import torch

from motion_planning.models import AttentionBeliefLRFF

from rational_factor.models.basis_functions import SeparableGaussianBasis
from rational_factor.models.belief_encoders import BasisAttentionEncoder, BeliefTokenizer
from rational_factor.models.factor_forms import LinearFF
from rational_factor.models.parameters import FixedParameters, RowStochasticDenseMatrixParameters


def _belief(order=(0, 1, 2)):
    means = torch.tensor([[[-1.0, 0.3, 1.2], [0.2, -0.7, 0.8]]], dtype=torch.float64)
    stds = torch.tensor([[[0.8, 1.1, 0.6], [0.9, 0.7, 1.2]]], dtype=torch.float64)
    coeff = torch.tensor([[0.2, 0.5, 0.3]], dtype=torch.float64)
    basis = SeparableGaussianBasis(
        FixedParameters(means[..., list(order)]),
        FixedParameters(stds[..., list(order)]),
    )
    return LinearFF(
        FixedParameters(coeff[..., list(order)]), basis,
        FixedParameters(coeff[..., list(order)]), basis,
    )


def _model():
    tokenizer = BeliefTokenizer(4, 8, basis_axis=-1, hidden_features=12)
    encoder = BasisAttentionEncoder(2, 6, tokenizer, num_heads=2, hidden_features=12)
    return AttentionBeliefLRFF(
        2, 1, encoder, 3, hidden_features=12, pair_hidden_features=12,
    ).double()


def test_pair_scores_are_row_stochastic_and_equivariant():
    torch.manual_seed(5)
    model = _model()
    belief = _belief()
    perm = [2, 0, 1]
    action = torch.tensor([0.4], dtype=torch.float64)
    assert isinstance(model.B, RowStochasticDenseMatrixParameters)
    context = model._condition(belief, action)
    B = model.B(**context).to_dense()
    torch.testing.assert_close(B.sum(-1), torch.ones(1, 3, dtype=B.dtype))
    perm_context = model._condition(_belief(perm), action)
    torch.testing.assert_close(
        model.B(**perm_context).to_dense(), B[:, perm][:, :, perm],
        rtol=1e-12, atol=1e-12,
    )
    torch.testing.assert_close(
        context[model._context_key][:, perm], perm_context[model._context_key],
        rtol=1e-12, atol=1e-12,
    )
    x = torch.randn(5, 2, dtype=torch.float64)
    torch.testing.assert_close(
        model.log_density(x, conditioner=x, action=action, belief=belief),
        model.log_density(x, conditioner=x, action=action, belief=_belief(perm)),
        rtol=1e-10, atol=1e-10,
    )
    torch.testing.assert_close(
        model.propagate(belief, action)(x),
        model.propagate(_belief(perm), action)(x),
        rtol=1e-10, atol=1e-10,
    )


def test_likelihood_propagation_and_gradients():
    torch.manual_seed(9)
    model = _model()
    belief = _belief()
    x = torch.randn(4, 2, dtype=torch.float64)
    u = torch.tensor([[-0.2], [0.1], [0.4], [0.8]], dtype=torch.float64)
    logp = model.log_density(x, conditioner=x, action=u, belief=belief)
    assert logp.shape == (4,) and torch.isfinite(logp).all()
    logp.sum().backward()
    for module in (model.parameter_net, model.pair_scores.network, model.encoder.tokenizer):
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters())

    propagated = model.propagate(belief, u[0])
    torch.testing.assert_close(
        propagated.norm_constant(), torch.ones(1, dtype=torch.float64),
        rtol=1e-10, atol=1e-10,
    )
    with pytest.raises(ValueError, match="single action"):
        model.propagate(belief, u)
