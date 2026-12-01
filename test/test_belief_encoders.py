"""Unit tests for trainable, permutation-invariant LinearFF belief encoders."""

import pytest
import torch

from rational_factor.models.basis_functions import GaussianBasis, SeparableGaussianBasis
from rational_factor.models.belief_encoders import (
    BeliefEncoder, EvaluationEncoder, FactorFormInnerProductEncoder,
    InnerProductEncoder, MomentEncoder, linear_ff_moments,
)
from rational_factor.models.factor_forms import LinearFF
from rational_factor.models.parameters import FixedParameters, TrainableParameters, PositiveParameters


def gaussian_basis(means, variances, *, trainable=False):
    means = torch.as_tensor(means, dtype=torch.float64).unsqueeze(0)
    variances = torch.as_tensor(variances, dtype=torch.float64)
    covariances = torch.diag_embed(variances).unsqueeze(0)
    provider = (lambda v: TrainableParameters(trainable_init_values=v)) if trainable else FixedParameters
    return GaussianBasis(provider(means), provider(covariances))


def belief(*, shift=0.0, reverse_g=False, reverse_h=False, swap=False,
           g_scale=1.0, h_scale=1.0, trainable=False, renormalize=True):
    g_means = [[-0.8 + shift, 0.1], [0.7 + shift, -0.5], [1.1 + shift, 0.8]]
    h_means = [[0.2 + shift, 0.3], [-0.4 + shift, -0.8]]
    g_var = [[0.9, 0.7], [0.6, 0.9], [0.8, 0.6]]
    h_var = [[0.7, 0.8], [1.0, 0.5]]
    a = torch.tensor([[0.25, 0.4, 0.35]], dtype=torch.float64) * g_scale
    c = torch.tensor([[0.65, 0.35]], dtype=torch.float64) * h_scale
    if reverse_g:
        g_means, g_var, a = g_means[::-1], g_var[::-1], a.flip(-1)
    if reverse_h:
        h_means, h_var, c = h_means[::-1], h_var[::-1], c.flip(-1)
    g = gaussian_basis(g_means, g_var, trainable=trainable)
    h = gaussian_basis(h_means, h_var, trainable=trainable)
    provider = (lambda v: TrainableParameters(trainable_init_values=v)) if trainable else FixedParameters
    if swap:
        g, h, a, c = h, g, c, a
    return LinearFF(provider(a), g, provider(c), h, renormalize_h=renormalize)


def encoders():
    return [
        InnerProductEncoder(2, 5, 7, hidden_features=20, num_hidden_layers=1).double(),
        FactorFormInnerProductEncoder(2, 5, 7, hidden_features=20, num_hidden_layers=1).double(),
        EvaluationEncoder(2, 5, 7, hidden_features=20, num_hidden_layers=1).double(),
    ]


def test_interfaces_shapes_and_trainable_input_locations():
    assert isinstance(encoders()[0], BeliefEncoder)
    p = belief()
    for encoder in encoders():
        assert encoder.encode(p).shape == (1, 7)
        torch.testing.assert_close(encoder(p), encoder.encode(p))
        assert torch.isfinite(encoder(p)).all()
        assert len(list(encoder.parameters())) > 0
        if hasattr(encoder, "xi"):
            assert isinstance(encoder.xi, GaussianBasis)
            mean, covariance = encoder.xi.means_covariances()
            assert mean.shape == (1, 5, 2)
            assert covariance.shape == (1, 5, 2, 2)
            assert torch.all(torch.linalg.eigvalsh(covariance) > 0)
            assert encoder.xi._params[0]().requires_grad
            assert covariance.requires_grad
        else:
            assert encoder.points.shape == (5, 2)
            assert encoder.points.requires_grad


def test_full_encoder_matches_direct_numerical_inner_products():
    p = belief()
    encoder = InnerProductEncoder(2, 4, 3).double()
    # Full covariance Gaussian basis can be integrated by direct numerical
    # quadrature on a grid for this 2D test case.
    x = torch.linspace(-5.5, 5.5, 155, dtype=torch.float64)
    y = torch.linspace(-5.5, 5.5, 155, dtype=torch.float64)
    X, Y = torch.meshgrid(x, y, indexing="ij")
    points = torch.stack([X.reshape(-1), Y.reshape(-1)], dim=-1)
    xi_values = encoder.xi(points)
    pdf = p(points)
    numerical = (xi_values * pdf[:, None]).sum(0) * (x[1] - x[0]) * (y[1] - y[0])
    torch.testing.assert_close(encoder.features(p)[0], numerical, atol=3e-6, rtol=1e-4)


@pytest.mark.parametrize("encoder", encoders())
def test_permutation_invariance_and_nearby_beliefs(encoder):
    p = belief()
    p_permuted = belief(reverse_g=True, reverse_h=True)
    ref = encoder.encode(p)
    torch.testing.assert_close(ref, encoder.encode(p_permuted), rtol=1e-12, atol=1e-12)
    close = encoder.encode(belief(shift=1e-4))
    far = encoder.encode(belief(shift=0.8))
    assert torch.norm(ref - close) < torch.norm(ref - far)
    assert torch.isfinite(close).all()


@pytest.mark.parametrize("encoder_type", [InnerProductEncoder, FactorFormInnerProductEncoder, EvaluationEncoder])
def test_factor_swap_invariance(encoder_type):
    encoder = (encoder_type(2, 4, 3).double())
    p = belief()
    p_swapped = belief(swap=True)
    torch.testing.assert_close(p(torch.zeros(1, 2, dtype=torch.float64)),
                               p_swapped(torch.zeros(1, 2, dtype=torch.float64)),
                               rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(encoder.encode(p), encoder.encode(p_swapped),
                               rtol=1e-12, atol=1e-12)


def test_factor_features_invariant_to_factor_rescaling_and_no_omega3():
    encoder = FactorFormInnerProductEncoder(2, 4, 3).double()
    original = belief()
    scaled = belief(g_scale=10.0, h_scale=0.1)
    torch.testing.assert_close(encoder.features(original), encoder.features(scaled),
                               atol=1e-12, rtol=1e-12)
    # The factor encoder never constructs a triple-overlap tensor or computes
    # belief.norm_constant(), which would reintroduce O(n_g*n_h) work.
    encoder.xi.Omega3 = lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("Omega3 called"))
    original.norm_constant = lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("norm called"))
    assert torch.isfinite(encoder.encode(original)).all()


@pytest.mark.parametrize("encoder", encoders())
def test_gradients_through_features_and_belief(encoder):
    p = belief(trainable=True)
    z = encoder.encode(p)
    loss = z.square().sum()
    loss.backward()
    for param in p.parameters():
        assert param.grad is not None
        assert torch.isfinite(param.grad).all()
    if hasattr(encoder, "xi"):
        mean_param = encoder.xi._params[0]._p
        covariance_factor_param = encoder.xi._params[1].factor._p
        assert mean_param.grad is not None and mean_param.grad.abs().sum() > 0
        assert covariance_factor_param.grad is not None and covariance_factor_param.grad.abs().sum() > 0
    else:
        assert encoder.points.grad is not None
        assert encoder.points.grad.abs().sum() > 0


def test_separable_gaussian_beliefs_supported():
    def sep(means):
        means = torch.tensor(means, dtype=torch.float64).reshape(1, 2, -1)
        return SeparableGaussianBasis(FixedParameters(means),
                                      PositiveParameters(fixed_values=torch.ones_like(means)))
    p = LinearFF(FixedParameters(torch.tensor([[0.5, 0.3]], dtype=torch.float64)),
                 sep([[-0.5, 1.0], [0.4, -0.8]]),
                 FixedParameters(torch.tensor([[0.7, 0.2]], dtype=torch.float64)),
                 sep([[0.1, -0.3], [-0.4, 1.1]]))
    for encoder in encoders():
        assert torch.isfinite(encoder.encode(p)).all()


def test_evaluation_features_equal_exact_belief_density():
    p = belief()
    encoder = EvaluationEncoder(2, 3, 4, points=torch.tensor(
        [[-0.2, 0.1], [0.2, -0.2], [0.9, 0.1]], dtype=torch.float64)).double()
    torch.testing.assert_close(encoder.features(p)[0], p(encoder.points), rtol=0, atol=0)


def test_reject_incompatible_inputs():
    encoder = InnerProductEncoder(2, 4, 5)
    with pytest.raises(TypeError, match="LinearFF"):
        encoder.encode(torch.zeros(2, 2))
    with pytest.raises(ValueError, match="dimension"):
        encoder.encode(LinearFF(
            FixedParameters(torch.ones(1, 1)),
            gaussian_basis([[0.]], [[1.]]),
            FixedParameters(torch.ones(1, 1)),
            gaussian_basis([[0.]], [[1.]]),
        ))
    with pytest.raises(ValueError, match="points"):
        EvaluationEncoder(2, 3, 4, points=torch.randn(2, 2))


def test_feature_locations_optimized_and_saved():
    encoder = InnerProductEncoder(2, 4, 3, hidden_features=12, num_hidden_layers=1).double()
    base = belief()
    mean_parameter = encoder.xi._params[0]._p
    cov_parameter = encoder.xi._params[1].factor._p
    old_mean, old_cov = mean_parameter.detach().clone(), cov_parameter.detach().clone()
    optimizer = torch.optim.SGD(encoder.parameters(), lr=0.2)
    optimizer.zero_grad()
    encoder(base).square().mean().backward()
    optimizer.step()
    assert not torch.equal(mean_parameter, old_mean)
    assert not torch.equal(cov_parameter, old_cov)
    assert any("_xi_modules" in key for key in encoder.state_dict())
    other = InnerProductEncoder(2, 4, 3, hidden_features=12, num_hidden_layers=1).double()
    other.load_state_dict(encoder.state_dict())
    torch.testing.assert_close(other(base), encoder(base), rtol=0, atol=0)


def test_full_gaussian_covariance_off_diagonal():
    encoder = InnerProductEncoder(2, 3, 4).double()
    with torch.no_grad():
        encoder.xi._params[1].factor._p[..., 0, 1] = 0.35
    covariance = encoder.xi.means_covariances()[1]
    assert torch.abs(covariance[..., 0, 1]).min() > 0
    assert torch.isfinite(encoder.encode(belief())).all()


def test_evaluation_encoder_for_absorbed_normalization():
    original = belief()
    absorbed = original.absorb_norm_constant()
    encoder = EvaluationEncoder(2, 4, 5).double()
    torch.testing.assert_close(encoder.features(original), encoder.features(absorbed),
                               rtol=1e-12, atol=1e-12)


def test_moment_encoder_matches_numerical_moments_and_invariances():
    # Verify exact analytical mean/cov against 2D grid quadrature for full Gaussian LinearFF.
    p = belief()
    x = torch.linspace(-6.5, 6.5, 175, dtype=torch.float64)
    y = torch.linspace(-6.5, 6.5, 175, dtype=torch.float64)
    X, Y = torch.meshgrid(x, y, indexing="ij")
    points = torch.stack([X.reshape(-1), Y.reshape(-1)], dim=-1)
    dx = (x[1] - x[0]) * (y[1] - y[0])
    pdf = p(points)
    num_mean = (points * pdf[:, None]).sum(0) * dx
    centered = points - num_mean
    num_cov = torch.einsum("ni,nj,n->ij", centered, centered, pdf) * dx

    mean, cov = linear_ff_moments(p)
    assert mean.shape == (1, 2) and cov.shape == (1, 2, 2)
    torch.testing.assert_close(mean[0], num_mean, atol=2e-5, rtol=1e-4)
    torch.testing.assert_close(cov[0], num_cov, atol=5e-5, rtol=1e-4)

    # Verify separable Gaussian LinearFF matches full Gaussian LinearFF moments.
    def sep(means, vars_):
        m = torch.tensor(means, dtype=torch.float64).T.unsqueeze(0)
        s = torch.tensor(vars_, dtype=torch.float64).sqrt().T.unsqueeze(0)
        return SeparableGaussianBasis(FixedParameters(m), FixedParameters(s))

    p_sep = LinearFF(
        FixedParameters(torch.tensor([[0.25, 0.4, 0.35]], dtype=torch.float64)),
        sep([[-0.8, 0.1], [0.7, -0.5], [1.1, 0.8]], [[0.9, 0.7], [0.6, 0.9], [0.8, 0.6]]),
        FixedParameters(torch.tensor([[0.65, 0.35]], dtype=torch.float64)),
        sep([[0.2, 0.3], [-0.4, -0.8]], [[0.7, 0.8], [1.0, 0.5]]),
        renormalize_h=True,
    )
    mean_sep, cov_sep = linear_ff_moments(p_sep)
    torch.testing.assert_close(mean_sep, mean, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(cov_sep, cov, atol=1e-12, rtol=1e-12)

    encoder = MomentEncoder(2, 7, mean_scale=3.0, cov_scale=2.0,
                            hidden_features=20, num_hidden_layers=1).double()
    ref = encoder.encode(p)
    assert ref.shape == (1, 7) and torch.isfinite(ref).all()
    # Permutation, factor-swap, and factor-rescaling invariance.
    torch.testing.assert_close(ref, encoder.encode(belief(reverse_g=True, reverse_h=True)),
                               atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(ref, encoder.encode(belief(swap=True)), atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(ref, encoder.encode(belief(g_scale=5.0, h_scale=0.2)),
                               atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(ref, encoder.encode(p.absorb_norm_constant()),
                               atol=1e-12, rtol=1e-12)
    # Differentiability into belief parameters and encoder MLP.
    p_train = belief(trainable=True)
    encoder.encode(p_train).square().sum().backward()
    for param in p_train.parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all()
    assert any(param.grad is not None and param.grad.abs().sum() > 0 for param in encoder.parameters())

