"""GMM estimation function for the Econ 588 firm-investment project."""
from scipy.optimize import minimize
import pandas as pd
import numpy as np
import numdifftools as nd
from data_generation.data_generation import generate_1, generate_2, generate_3, generate_4, generate_5

# Moment conditions function
def gmm_moment(params, data):
  alpha, phi = params

  A = data["A"].to_numpy(copy=True)
  s = data["s"].to_numpy(copy=True)
  Y = data["Y"].to_numpy(copy=True)

  epsilon = A**alpha - 1 + s - phi * Y

  m = np.column_stack((epsilon, A * epsilon, s * epsilon)) # Instruments 1, A, and s. Note this m var includes all obs so it is not m_i as we usually define

  return m

# Define objective function
def gmm_objective(params, data, W):

  m = gmm_moment(params, data)
  m_bar = np.mean(m, axis=0)

  return m_bar @ W @ m_bar



# Minimize objective function
def gmm_minimization(data, W):
    start = np.array([0.5, 0.5])
    bounds = [(1e-8, None), (1e-8, None)]  # alpha > 0, phi > 0

    result = minimize(
        gmm_objective,
        x0=start,
        args=(data, W),
        method="L-BFGS-B",
        bounds=bounds,
    )

    if not result.success:
        raise RuntimeError(result.message)

    # Obtain theoretical standard errors
    alpha, phi = result.x
    params_hat = np.array([alpha, phi])

    m = gmm_moment(params_hat, data) # (n_obs, 3)
    m_bar = np.mean(m, axis=0) # (1, 3)
    n_obs = m.shape[0]

    G = nd.Jacobian(lambda params: np.mean(gmm_moment(params, data), axis=0))(params_hat) # (3, 2), 3 instruments, 2 parameters

    sigma = (m.T @ m) / n_obs - np.outer(m_bar, m_bar) # Var(m_i(Beta_hat))
    sigma_inv = np.linalg.inv(sigma)
    V = np.linalg.inv(G.T @ sigma_inv @ G) # Save the original covariance matrix for delta method
    gmm_cov = V / n_obs # Simplified variance formula using W_optimal

    se_alpha, se_phi = np.sqrt(np.diag(gmm_cov))
    return alpha, phi, se_alpha, se_phi, V[1, 1] # We only need var(phi) for delta method

