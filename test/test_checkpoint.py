from pathlib import Path
import torch

from motion_planning.mdp import NeuralBeliefLRFF
from rational_factor.models.basis_functions import SeparableGaussianBasis
from rational_factor.models.belief_encoders import MomentEncoder
from rational_factor.models.factor_forms import LinearFF
from rational_factor.models.parameters import PositiveParameters, TrainableParameters
from rational_factor.tools.checkpoint import (
    load_model_package,
    load_modules,
    save_model_package,
)


def _make_belief_and_model(seed: int):
    torch.manual_seed(seed)
    dim = 2
    action_dim = 1
    n_basis = 4

    means = TrainableParameters.random_init(shape=(1, dim, n_basis))
    stds = PositiveParameters.random_init(shape=(1, dim, n_basis), mean=0.5, std=0.1, epsilon=1e-2)
    phi = SeparableGaussianBasis(mean_params=means, std_params=stds, coeffs=None)
    g_coeffs = PositiveParameters.random_init(shape=(1, n_basis), mean=1.0, std=0.2, epsilon=1e-3)
    h_coeffs = PositiveParameters.random_init(shape=(1, n_basis), mean=1.0, std=0.2, epsilon=1e-3)
    belief = LinearFF(g_coeffs, phi, h_coeffs, phi, renormalize_h=True)

    encoder = MomentEncoder(dim=dim, encoding_dim=4, hidden_features=16, num_hidden_layers=1)
    model = NeuralBeliefLRFF(
        features=dim,
        action_features=action_dim,
        encoder=encoder,
        n_g_basis=n_basis,
        n_psi_basis=n_basis,
        hidden_features=16,
        num_hidden_layers=1,
    )
    return belief, model


def test_save_and_load_model_package_roundtrip(tmp_path):
    script_path = Path("scripts/experiments/neural_rff/lrff_test.py")
    belief_src, model_src = _make_belief_and_model(seed=0)

    saved_path = save_model_package(
        script_path,
        problem="kinematic_unicycle",
        modules={"belief": belief_src, "model": model_src},
        config={"n_basis": 4, "dim": 2},
        extra={"best_loss": 1.23},
        models_root=tmp_path,
    )

    assert saved_path.exists()
    assert saved_path.parent == tmp_path / "experiments" / "neural_rff"
    assert saved_path.name.startswith("lrff_test-")
    assert saved_path.suffix == ".pt"

    # Second save must generate a different name and not overwrite the first.
    saved_path_2 = save_model_package(
        script_path,
        problem="kinematic_unicycle",
        modules={"belief": belief_src, "model": model_src},
        models_root=tmp_path,
    )
    assert saved_path_2.exists()
    assert saved_path_2 != saved_path

    # Load into fresh differently-initialized modules and verify identical outputs.
    pkg = load_model_package(saved_path)
    assert pkg["problem"] == "kinematic_unicycle"
    assert pkg["script"] == "scripts/experiments/neural_rff/lrff_test.py"
    assert pkg["config"] == {"n_basis": 4, "dim": 2}
    assert pkg["extra"] == {"best_loss": 1.23}

    belief_dst, model_dst = _make_belief_and_model(seed=99)
    load_modules(pkg, {"belief": belief_dst, "model": model_dst})

    x = torch.randn(5, 2)
    u = torch.randn(1)
    with torch.no_grad():
        assert torch.allclose(belief_src.log_density(x), belief_dst.log_density(x))
        next_src = model_src.propagate(belief_src, u)
        next_dst = model_dst.propagate(belief_dst, u)
        assert torch.allclose(next_src.log_density(x), next_dst.log_density(x))
