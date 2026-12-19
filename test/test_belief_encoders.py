"""Unit tests for trainable, permutation-invariant LinearFF belief encoders."""

import pytest
import torch

from rational_factor.models.basis_functions import GaussianBasis, SeparableGaussianBasis
from rational_factor.models.belief_encoders import (
    BeliefEncoder, ClampedBeliefEncoder, EvaluationEncoder,
    FactorFormInnerProductEncoder, GaussianFFEncoder, InnerProductEncoder,
    LinearFFEncoder, MomentEncoder, RidgeSplineEncoder,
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


def test_ridge_spline_encoder_shapes_gradients_and_gaussian_assert():
    encoder = RidgeSplineEncoder(
        2, n_features=4, encoding_dim=5, n_knots=5, hidden_features=16, num_hidden_layers=1
    ).double()
    p = belief()
    features = encoder.features(p)
    encoded = encoder.encode(p)
    assert features.shape == (1, 4)
    assert encoded.shape == (1, 5)
    assert torch.isfinite(features).all() and torch.isfinite(encoded).all()
    assert abs(encoder._expand_gmm(p)[0].sum().item() - 1.0) < 1e-10
    knots = encoder.knots()
    assert knots.shape == (4, 5)
    assert torch.all(knots[:, 1:] > knots[:, :-1])

    encoded.square().sum().backward()
    assert torch.isfinite(encoder.directions.grad).all()
    assert encoder.directions.grad.abs().sum() > 0
    assert encoder.spline_coeffs.grad.abs().sum() > 0
    assert encoder.knot_gap_raw.grad.abs().sum() > 0

    with pytest.raises(AssertionError, match="Gaussian"):
        from rational_factor.models.basis_functions import BernsteinBasis
        encoder.features(LinearFF(
            FixedParameters(torch.ones(1, 3, dtype=torch.float64)),
            BernsteinBasis(2, 3, dtype=torch.float64),
            FixedParameters(torch.ones(1, 3, dtype=torch.float64)),
            BernsteinBasis(2, 3, dtype=torch.float64),
        ))


def test_ridge_spline_matches_numerical_expectation_and_identity():
    torch.manual_seed(0)
    encoder = RidgeSplineEncoder(
        2, n_features=3, encoding_dim=2, n_knots=5, hidden_features=8, num_hidden_layers=1
    ).double()
    p = belief()
    features = encoder.features(p)

    xs = torch.linspace(-6.0, 6.0, 181, dtype=torch.float64)
    ys = torch.linspace(-6.0, 6.0, 181, dtype=torch.float64)
    X, Y = torch.meshgrid(xs, ys, indexing="ij")
    points = torch.stack([X.reshape(-1), Y.reshape(-1)], dim=-1)
    pdf = p(points)
    area = (xs[1] - xs[0]) * (ys[1] - ys[0])
    directions = encoder.unit_directions()
    for k in range(3):
        numerical = (encoder.eval_ridge(points @ directions[k], k) * pdf).sum() * area
        torch.testing.assert_close(features[0, k], numerical, atol=5e-4, rtol=1e-4)

    with torch.no_grad():
        encoder.spline_coeffs[0].copy_(encoder.knots()[0])
    weights, means, _ = encoder._expand_gmm(p)
    expected = (encoder.unit_directions()[0] * (weights[:, None] * means).sum(0)).sum()
    torch.testing.assert_close(encoder.features(p)[0, 0], expected, atol=1e-12, rtol=0)


def test_ridge_spline_on_random_gaussian_linearff():
    torch.manual_seed(3)
    for dim, n_g, n_h in [(2, 2, 2), (3, 3, 2), (4, 2, 3)]:
        g_mean = torch.randn(1, n_g, dim, dtype=torch.float64)
        h_mean = torch.randn(1, n_h, dim, dtype=torch.float64)
        g_factor = torch.randn(1, n_g, dim, dim, dtype=torch.float64)
        h_factor = torch.randn(1, n_h, dim, dim, dtype=torch.float64)
        g_cov = g_factor @ g_factor.transpose(-1, -2) + 0.25 * torch.eye(dim, dtype=torch.float64)
        h_cov = h_factor @ h_factor.transpose(-1, -2) + 0.25 * torch.eye(dim, dtype=torch.float64)
        p = LinearFF(
            FixedParameters(torch.softmax(torch.randn(1, n_g, dtype=torch.float64), dim=-1)),
            GaussianBasis(FixedParameters(g_mean), FixedParameters(g_cov)),
            FixedParameters(torch.softmax(torch.randn(1, n_h, dtype=torch.float64), dim=-1)),
            GaussianBasis(FixedParameters(h_mean), FixedParameters(h_cov)),
        )
        encoder = RidgeSplineEncoder(
            dim, n_features=5, encoding_dim=6, n_knots=4, hidden_features=12, num_hidden_layers=1
        ).double()
        out = encoder.encode(p)
        assert out.shape == (1, 6)
        assert torch.isfinite(out).all()
        assert abs(encoder._expand_gmm(p)[0].sum().item() - 1.0) < 1e-8
        out.square().mean().backward()
        assert torch.isfinite(encoder.directions.grad).all()
        assert encoder.directions.grad.abs().sum() > 0


def test_clamp_linear_ff_std_separable_and_full_gaussian():
    # Separable Gaussian belief with one narrow axis and one wide axis.
    means = torch.tensor([[[0.5, -0.5], [1.0, 2.0]]], dtype=torch.float64)
    stds = torch.tensor([[[0.05, 0.2], [0.8, 0.1]]], dtype=torch.float64)
    basis = SeparableGaussianBasis(
        TrainableParameters(trainable_init_values=means),
        TrainableParameters(trainable_init_values=stds),
    )
    a = FixedParameters(torch.tensor([[0.4, 0.6]], dtype=torch.float64))
    c = FixedParameters(torch.tensor([[0.7, 0.3]], dtype=torch.float64))
    p = LinearFF(a, basis, c, basis, renormalize_h=False)

    min_std = [0.5, 0.3]
    clamped = GaussianFFEncoder.clamp_belief(p, min_std)
    _, clamped_stds = clamped.phi.means_stds()
    expected = torch.tensor([[[0.5, 0.5], [0.8, 0.3]]], dtype=torch.float64)
    torch.testing.assert_close(clamped_stds, expected)
    assert clamped.is_auto_normalized()
    assert clamped.phi is clamped.psi

    # Spread-out belief has strictly larger marginal variance along the clamped axis.
    _, cov_orig = MomentEncoder.moments(p)
    _, cov_clamped = MomentEncoder.moments(clamped)
    assert cov_clamped[0, 0, 0] > cov_orig[0, 0, 0]

    # Full-covariance Gaussian belief with per-axis and partial-zero clamping.
    p_full = belief()
    clamped_full = GaussianFFEncoder.clamp_belief(p_full, [1.5, 0.0])
    _, cov_phi = clamped_full.phi.means_covariances()
    _, cov_orig_phi = p_full.phi.means_covariances()
    assert bool((torch.linalg.eigvalsh(cov_phi) > 0).all())
    assert bool((cov_phi[..., 0, 0] >= 1.5**2 - 1e-10).all())
    torch.testing.assert_close(cov_phi[..., 1, 1], cov_orig_phi[..., 1, 1])


def test_encoders_with_min_std_and_clamped_wrapper():
    torch.manual_seed(0)
    means = torch.tensor([[[0.2, -0.3], [0.4, 0.1]]], dtype=torch.float64)
    stds = torch.tensor([[[0.02, 0.03], [0.05, 0.04]]], dtype=torch.float64)
    basis = SeparableGaussianBasis(FixedParameters(means), FixedParameters(stds))
    a = FixedParameters(torch.tensor([[0.5, 0.5]], dtype=torch.float64))
    c = FixedParameters(torch.tensor([[0.3, 0.7]], dtype=torch.float64))
    p = LinearFF(a, basis, c, basis, renormalize_h=True)
    min_std = [0.6, 0.4]
    p_clamped = GaussianFFEncoder.clamp_belief(p, min_std)

    for cls, kwargs in [
        (MomentEncoder, dict(dim=2, encoding_dim=5, hidden_features=16, num_hidden_layers=1)),
        (InnerProductEncoder, dict(dim=2, n_basis=4, encoding_dim=5, hidden_features=16, num_hidden_layers=1)),
        (FactorFormInnerProductEncoder, dict(dim=2, n_basis=4, encoding_dim=5, hidden_features=16, num_hidden_layers=1)),
        (EvaluationEncoder, dict(dim=2, n_points=4, encoding_dim=5, hidden_features=16, num_hidden_layers=1)),
        (RidgeSplineEncoder, dict(dim=2, n_features=4, encoding_dim=5, hidden_features=16, num_hidden_layers=1)),
    ]:
        torch.manual_seed(7)
        plain = cls(**kwargs).double()
        torch.manual_seed(7)
        direct = cls(**kwargs, min_std=min_std).double()
        wrapped = ClampedBeliefEncoder(plain, min_std=min_std).double()

        ref = plain.encode(p_clamped)
        torch.testing.assert_close(direct.encode(p), ref)
        torch.testing.assert_close(wrapped.encode(p), ref)
        assert not torch.allclose(plain.encode(p), ref)


def test_normalize_belief_handles_subnormalized_collision_beliefs():
    means = torch.tensor([[[0.2, -0.3], [0.4, 0.1]]], dtype=torch.float64)
    stds = torch.tensor([[[0.05, 0.08], [0.06, 0.07]]], dtype=torch.float64)
    basis = SeparableGaussianBasis(FixedParameters(means), FixedParameters(stds))
    a = FixedParameters(torch.tensor([[0.5, 0.5]], dtype=torch.float64))
    c = torch.tensor([[0.3, 0.7]], dtype=torch.float64)
    p_unit = LinearFF(a, basis, FixedParameters(c), basis, renormalize_h=True).absorb_norm_constant()
    # Simulate a sub-normalized collision-conditional belief (total mass = 0.25, renormalize_h=False).
    p_sub = LinearFF(
        a, basis, FixedParameters(0.25 * p_unit.c()), basis, renormalize_h=False
    )
    min_std = [0.5, 0.4]

    for cls, kwargs in [
        (InnerProductEncoder, dict(dim=2, n_basis=4, encoding_dim=5, hidden_features=16, num_hidden_layers=1)),
        (FactorFormInnerProductEncoder, dict(dim=2, n_basis=4, encoding_dim=5, hidden_features=16, num_hidden_layers=1)),
        (EvaluationEncoder, dict(dim=2, n_points=4, encoding_dim=5, hidden_features=16, num_hidden_layers=1)),
        (MomentEncoder, dict(dim=2, encoding_dim=5, hidden_features=16, num_hidden_layers=1)),
        (RidgeSplineEncoder, dict(dim=2, n_features=4, encoding_dim=5, hidden_features=16, num_hidden_layers=1)),
    ]:
        torch.manual_seed(11)
        enc_norm = cls(**kwargs, normalize_belief=True).double()
        torch.testing.assert_close(enc_norm.encode(p_sub), enc_norm.encode(p_unit), atol=1e-10, rtol=1e-10)

        torch.manual_seed(11)
        enc_both = cls(**kwargs, min_std=min_std, normalize_belief=True).double()
        torch.testing.assert_close(enc_both.encode(p_sub), enc_both.encode(p_unit), atol=1e-10, rtol=1e-10)


