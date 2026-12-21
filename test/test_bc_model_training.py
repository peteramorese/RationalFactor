"""Small unicycle training and checkpoint regression for attention RFFs."""

import torch

from motion_planning.models import (
    AttentionBeliefLRFF, NeuralActionLRFF, NeuralActionQRFF,
    NeuralBeliefLRFF, build_belief_model,
)
from rational_factor.models.basis_functions import SeparableGaussianBasis
from rational_factor.models.factor_forms import LinearFF, QuadraticFF
from rational_factor.models.parameters import DenseMatrixParameters, FixedParameters
from rational_factor.tools.checkpoint import load_model_package, save_model_package
from scripts.experiments.neural_rff import train_bc_model
from scripts.experiments.neural_rff.test_rollouts import _build_and_load


def test_factory_selects_architecture():
    moment = train_bc_model.load_config("kinematic_unicycle")
    attention = train_bc_model.load_config("kinematic_unicycle_attention_smoke")
    assert isinstance(build_belief_model(moment, 3, 1), NeuralBeliefLRFF)
    assert isinstance(build_belief_model(attention, 3, 1), AttentionBeliefLRFF)


def test_moved_action_models_predict_and_propagate():
    basis = SeparableGaussianBasis(
        FixedParameters(torch.tensor([[[-1.0, 1.0]]])),
        FixedParameters(torch.ones(1, 1, 2)),
    )
    coefficients = FixedParameters(torch.ones(1, 2))
    x, u = torch.tensor([[0.2], [-0.5]]), torch.tensor([0.1])
    linear = NeuralActionLRFF(
        coefficients, basis, basis, 1, hidden_features=8, num_hidden_layers=1
    )
    initial_linear = LinearFF(coefficients, basis, coefficients, basis)
    assert torch.isfinite(linear.log_density(x, conditioner=x, action=u)).all()
    assert torch.isfinite(linear.propagate(initial_linear, u).log_density(x)).all()

    factor = DenseMatrixParameters(FixedParameters(torch.eye(2).unsqueeze(0)))
    quadratic = NeuralActionQRFF(
        factor, basis, basis, 1, hidden_features=8, num_hidden_layers=1
    )
    initial_quadratic = QuadraticFF.from_rff(quadratic, factor, basis)
    assert torch.isfinite(quadratic.log_density(x, conditioner=x, action=u)).all()
    assert torch.isfinite(quadratic.propagate(initial_quadratic, u).log_density(x)).all()


def test_attention_unicycle_train_save_load(tmp_path, monkeypatch):
    cfg = train_bc_model.load_config("kinematic_unicycle_attention_smoke")
    cfg["output_dir"] = str(tmp_path / "plots")
    cfg["run_name"] = "attention-smoke-test"

    def save_to_temp(script_path, problem, modules, **kwargs):
        return save_model_package(
            script_path, problem, modules, models_root=tmp_path / "models", **kwargs
        )

    monkeypatch.setattr(train_bc_model, "save_model_package", save_to_temp)
    path = train_bc_model.train_from_config(cfg)
    assert path.name == "train_bc_model-attention-smoke-test.pt"
    package = load_model_package(path)
    assert package["config"]["architecture"] == "attention_lrff"
    _, _, belief, model, dtype = _build_and_load(package, torch.device("cpu"))
    assert isinstance(model.base_density, AttentionBeliefLRFF)
    for key, value in package["modules"]["model"].items():
        torch.testing.assert_close(model.state_dict()[key], value, rtol=0, atol=0)
    x = torch.zeros(2, model.base_density.features, dtype=dtype)
    u = torch.zeros(2, model.base_density.action_features, dtype=dtype)
    assert torch.isfinite(model.log_density(x, conditioner=x, action=u, belief=belief)).all()
