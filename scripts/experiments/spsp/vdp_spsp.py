import torch
from rational_factor.models.parameters import TrainableParameters, PositiveParameters, param_group_iter, DenseMatrixFactorization
from rational_factor.tools.analysis import avg_log_likelihood, check_pdf_valid, check_conditional_pdf_valid
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from pathlib import Path
from rational_factor.models.basis_functions import SeparableGaussianBasis
from rational_factor.models.sum_prod_basis import SumProdBasis
from rational_factor.models.factor_forms import QuadraticRFF, QuadraticFF, LinearRFF, LinearFF
import rational_factor.models.train as train
import rational_factor.models.loss as loss
import rational_factor.tools.propagate as propagate
from rational_factor.tools.visualization import plot_belief
from rational_factor.systems.problems import FULLY_OBSERVABLE_PROBLEMS
import matplotlib.pyplot as plt


if __name__ == "__main__":
    problem = FULLY_OBSERVABLE_PROBLEMS["van_der_pol"]
    
    ###
    use_gpu = torch.cuda.is_available()
    n_leaf_basis = 100
    n_output_basis = 400
    tran_params = {
        "n_epochs_per_group": [5, 5], # basis, weights
        "iterations": 30,
        "lr_basis": 5e-3,
        "lr_weights": 5e-2,
    }
    init_params = {
        "n_epochs_per_group": [20, 5], # basis, weights
        "iterations": 20,
        "lr_basis": 5e-3,
        "lr_weights": 1e-2,
    }

    batch_size = 256
    n_timesteps_prop = problem.n_timesteps
    var_reg_strength = 5e-1
    ###

    device = torch.device("cuda" if use_gpu else "cpu")
    print("Using GPU: ", use_gpu)
    print("Device: ", device)

    system = problem.system
    x0 = problem.train_initial_state_data()
    x_k, x_kp1 = problem.train_state_transition_data()
    traj_data = problem.test_data()

    x0_dataloader = DataLoader(TensorDataset(x0), batch_size=batch_size, shuffle=True, pin_memory=use_gpu)
    xp_dataloader = DataLoader(TensorDataset(x_kp1, x_k), batch_size=batch_size, shuffle=True, pin_memory=use_gpu)

    # Create parameters
    phi_means = TrainableParameters.random_init(shape=(1, system.dim(), n_leaf_basis), mean=torch.tensor([0.0]), std=torch.tensor([5.0])).to(device)
    psi_means = TrainableParameters.random_init(shape=(1, system.dim(), n_leaf_basis), mean=torch.tensor([0.0]), std=torch.tensor([5.0])).to(device)
    psi0_means = TrainableParameters.random_init(shape=(1,system.dim(), n_leaf_basis), mean=torch.tensor([0.0]), std=torch.tensor([5.0])).to(device)
    phi_stds = PositiveParameters.random_init(shape=(1,system.dim(), n_leaf_basis), mean=torch.tensor([5.0]), std=torch.tensor([10.0]), epsilon=1e-1).to(device)
    psi_stds = PositiveParameters.random_init(shape=(1,system.dim(), n_leaf_basis), mean=torch.tensor([5.0]), std=torch.tensor([10.0]), epsilon=1e-1).to(device)
    psi0_stds = PositiveParameters.random_init(shape=(1, system.dim(), n_leaf_basis), mean=torch.tensor([5.0]), std=torch.tensor([10.0]), epsilon=1e-1).to(device)

    # Matrix coefficients for sum product basis functions
    phi_matrix_coeffs = PositiveParameters.random_init(shape=(1, system.dim(), n_output_basis, n_leaf_basis), mean=torch.tensor([1.0]), std=torch.tensor([1.0]), epsilon=0.0).to(device)
    psi_matrix_coeffs = PositiveParameters.random_init(shape=(1, system.dim(), n_output_basis, n_leaf_basis), mean=torch.tensor([1.0]), std=torch.tensor([1.0]), epsilon=0.0).to(device)
    psi0_matrix_coeffs = PositiveParameters.random_init(shape=(1, system.dim(), n_output_basis, n_leaf_basis), mean=torch.tensor([1.0]), std=torch.tensor([1.0]), epsilon=0.0).to(device)

    #eye = torch.eye(n_output_basis, n_leaf_basis).repeat(1, system.dim(), 1, 1)
    #phi_matrix_coeffs = PositiveParameters.random_init(shape=(1, system.dim(), n_output_basis, n_leaf_basis), mean=torch.tensor([1.0]), std=torch.tensor([1.0]), epsilon=10.0).to(device)
    #psi_matrix_coeffs = PositiveParameters.random_init(shape=(1, system.dim(), n_output_basis, n_leaf_basis), mean=torch.tensor([1.0]), std=torch.tensor([1.0]), epsilon=10.0).to(device)
    #psi0_matrix_coeffs = PositiveParameters.random_init(shape=(1, system.dim(), n_output_basis, n_leaf_basis), mean=torch.tensor([1.0]), std=torch.tensor([1.0]), epsilon=10.0).to(device)

    g_coeffs = PositiveParameters.random_init(shape=(1, n_output_basis), mean=torch.tensor([1.0]), std=torch.tensor([1.0]), epsilon=1e-3).to(device)
    h0_coeffs = PositiveParameters.random_init(shape=(1, n_output_basis), mean=torch.tensor([1.0]), std=torch.tensor([1.0])).to(device)

    B_params = PositiveParameters.random_init(shape=(1, n_output_basis, n_output_basis), mean=torch.tensor([1.0]), std=torch.tensor([1.0])).to(device)
    P_params = PositiveParameters.random_init(shape=(1, n_output_basis, n_output_basis), mean=torch.tensor([1.0]), std=torch.tensor([1.0]), normalization_dim=2).to(device)
    B = DenseMatrixFactorization(B_params)
    P = DenseMatrixFactorization(P_params)

    # Create basis functions
    phi_leaf_basis = SeparableGaussianBasis(phi_means, phi_stds)
    psi_leaf_basis = SeparableGaussianBasis(psi_means, psi_stds)
    psi0_leaf_basis = SeparableGaussianBasis(psi0_means, psi0_stds)

    g_basis = SumProdBasis(n_output_basis, phi_leaf_basis, phi_matrix_coeffs, coeffs=g_coeffs)
    psi_basis = SumProdBasis(n_output_basis, psi_leaf_basis, psi_matrix_coeffs)
    h0_basis = SumProdBasis(n_output_basis, psi0_leaf_basis, psi0_matrix_coeffs, coeffs=h0_coeffs)

    # Create and train the transition model
    tran_model = LinearRFF(g_basis, psi_basis, B, P)

    print("Training transition model")
    mle_loss_fn = loss.conditional_mle_loss
    
    rff_basis_params = param_group_iter([phi_means, phi_stds, psi_means, psi_stds])
    rff_weight_params = param_group_iter([g_coeffs, phi_matrix_coeffs, psi_matrix_coeffs, B_params, P_params])
    optimizers ={"basis": torch.optim.Adam(rff_basis_params, lr=tran_params["lr_basis"]), "weights": torch.optim.Adam(rff_weight_params, lr=tran_params["lr_weights"])} 

    tran_model, best_loss_tran, training_time_tran = train.train_iterate(tran_model,
        xp_dataloader,
        {"mle": mle_loss_fn}, 
        optimizers,
        device=device,
        epochs_per_group=tran_params["n_epochs_per_group"],
        iterations=tran_params["iterations"],
        verbose=True,
        use_best="mle")
    print("Done! \n")


    #box_lows = tuple(problem.plot_region().low.tolist())
    #box_highs = tuple(problem.plot_region().high.tolist())
    #check_conditional_pdf_valid(tran_model, (box_lows, box_highs), (box_lows, box_highs), n_samples=1000, n_conditioner_samples=10, device=device)

    #input("...")

    # Freeze parameters of g
    phi_means.set_requires_grad(False)
    phi_stds.set_requires_grad(False)
    phi_matrix_coeffs.set_requires_grad(False)
    psi_means.set_requires_grad(False)
    psi_stds.set_requires_grad(False)
    psi_matrix_coeffs.set_requires_grad(False)
    g_coeffs.set_requires_grad(False)
    B_params.set_requires_grad(False)
    P_params.set_requires_grad(False)

    init_model = LinearFF.from_rff(tran_model, h0_basis).to(device)

    print("Training initial model")
    mle_loss_fn = loss.mle_loss

    ff_basis_params = param_group_iter([psi0_means, psi0_stds])
    ff_weight_params = param_group_iter([h0_coeffs, psi0_matrix_coeffs])
    optimizers = {"basis": torch.optim.Adam(ff_basis_params, lr=init_params["lr_basis"]), "weights": torch.optim.Adam(ff_weight_params, lr=init_params["lr_weights"])}

    init_model, best_loss_init, training_time_init = train.train_iterate(init_model, 
        x0_dataloader, 
        {"mle": mle_loss_fn}, 
        optimizers,
        device=device,
        epochs_per_group=init_params["n_epochs_per_group"],
        iterations=init_params["iterations"],
        verbose=True,
        use_best="mle")
    print("Done! \n")

    print(f"Transition model loss: {best_loss_tran:.4f}, training time: {training_time_tran:.2f} seconds")
    print(f"Initial model loss: {best_loss_init:.4f}, training time: {training_time_init:.2f} seconds")

    # Analysis
    #analysis_device = torch.device("cpu")
    analysis_device = torch.device("cuda")
    init_model = init_model.to(analysis_device).eval()
    tran_model = tran_model.to(analysis_device).eval()

    box_lows = tuple(problem.plot_region().low.tolist())
    box_highs = tuple(problem.plot_region().high.tolist())

    belief_seq = [belief.to(analysis_device).eval() for belief in propagate.propagate(init_model, tran_model, n_steps=n_timesteps_prop)]

    ll_per_step = []
    for i in range(n_timesteps_prop):
        data_i = traj_data[i].to(analysis_device)
        ll = avg_log_likelihood(belief_seq[i], data_i)
        ll_per_step.append(float(ll.detach().cpu()))
        print(f"Avg log-likelihood at time {i}: {ll_per_step[-1]:.6f}")

    fig, axes = plt.subplots(2, n_timesteps_prop, figsize=(20, 10))
    fig.suptitle("Beliefs at each time step")
    for i in range(n_timesteps_prop):
        #print("Printing belief: ", i)
        check_pdf_valid(belief_seq[i], (box_lows, box_highs))
        plot_belief(axes[1, i], belief_seq[i], x_range=(box_lows[0], box_highs[0]), y_range=(box_lows[1], box_highs[1]))
        
        axes[0, i].scatter(traj_data[i][:, 0], traj_data[i][:, 1], s=1)
        axes[0, i].set_aspect("equal")
        axes[0, i].set_xlim(box_lows[0], box_highs[0])
        axes[0, i].set_ylim(box_lows[1], box_highs[1])
    

    output_dir = Path("figures/spsp/vdp")
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_dir / "sp_beliefs.png", dpi=1000)
    print(f"Saved beliefs to {output_dir / 'sp_beliefs.png'}")
    #plt.show()


