from estimation.gmm_estimation import gmm_minimization, gmm_moment
from estimation.mle_estimation import mle_minimization
from data_generation.data_generation import generate_1, generate_2, generate_3, generate_4, generate_5
import numpy as np
import pandas as pd


# Scenario 1
def simulation_1(n_obs, n_iter, alpha_true, phi_true, sigma_u, rng):
  results = []

  for _ in range(n_iter):
    data = generate_1(n_obs, alpha_true, phi_true, sigma_u, rng)

    # Set first weighting matrix as the identity matrix
    W0 = np.eye(3)
    alpha_1, phi_1 = gmm_minimization(data, W0)

    # Calculate the moment covariance at the first-step estimates
    m = gmm_moment((alpha_1, phi_1), data)  # (n_obs, 3)
    S_hat = (m.T @ m) / len(data) # (3, 3)
    W1 = np.linalg.inv(S_hat)

    alpha_mle, phi_mle, sigma_mle = mle_minimization(data)
    alpha_gmm, phi_gmm = gmm_minimization(data, W1)

    results.append({
        "alpha_true": alpha_true,
        "phi_true": phi_true,
        "sigma_u_true": sigma_u,
        "alpha_mle": alpha_mle,
        "phi_mle": phi_mle,
        "sigma_u_mle": sigma_mle,
        "alpha_gmm": alpha_gmm,
        "phi_gmm": phi_gmm,
    })

  return pd.DataFrame(results)


# Scenario 2
def simulation_2(n_obs, n_iter, alpha_true, phi_true, sigma_u, rng):
  results = []

  for _ in range(n_iter):
    data = generate_2(n_obs, alpha_true, phi_true, sigma_u, rng)

    # Set first weighting matrix as the identity matrix
    W0 = np.eye(3)
    alpha_1, phi_1 = gmm_minimization(data, W0)

    # Calculate the moment covariance at the first-step estimates
    m = gmm_moment((alpha_1, phi_1), data)  # (n_obs, 3)
    S_hat = (m.T @ m) / len(data) # (3, 3)
    W1 = np.linalg.inv(S_hat)

    alpha_mle, phi_mle, sigma_mle = mle_minimization(data)
    alpha_gmm, phi_gmm = gmm_minimization(data, W1)

    results.append({
        "alpha_true": alpha_true,
        "phi_true": phi_true,
        "sigma_u_true": sigma_u,
        "alpha_mle": alpha_mle,
        "phi_mle": phi_mle,
        "sigma_u_mle": sigma_mle,
        "alpha_gmm": alpha_gmm,
        "phi_gmm": phi_gmm,
    })

  return pd.DataFrame(results)


# Scenario 3
def simulation_3(n_obs, n_iter, alpha_true, phi_true, sigma_u, rng):
  results = []

  for _ in range(n_iter):
    data = generate_3(n_obs, alpha_true, phi_true, sigma_u, rng)

    # Set first weighting matrix as the identity matrix
    W0 = np.eye(3)
    alpha_1, phi_1 = gmm_minimization(data, W0)

    # Calculate the moment covariance at the first-step estimates
    m = gmm_moment((alpha_1, phi_1), data)  # (n_obs, 3)
    S_hat = (m.T @ m) / len(data) # (3, 3)
    W1 = np.linalg.inv(S_hat) # Optimal weighting matrix for gmm calculation

    alpha_mle, phi_mle, sigma_mle = mle_minimization(data)
    alpha_gmm, phi_gmm = gmm_minimization(data, W1)

    results.append({
        "alpha_true": alpha_true,
        "phi_true": phi_true,
        "sigma_u_true": sigma_u,
        "alpha_mle": alpha_mle,
        "phi_mle": phi_mle,
        "sigma_u_mle": sigma_mle,
        "alpha_gmm": alpha_gmm,
        "phi_gmm": phi_gmm,
    })

  return pd.DataFrame(results)



# Scenario 4
def simulation_4(n_obs, n_iter, alpha_true, phi_true, sigma_u, rng, strength_of_violation):
  results = []

  for _ in range(n_iter):
    data = generate_4(n_obs, alpha_true, phi_true, sigma_u, rng, strength_of_violation)

    # Set first weighting matrix as the identity matrix
    W0 = np.eye(3)
    alpha_1, phi_1 = gmm_minimization(data, W0)

    # Calculate the moment covariance at the first-step estimates
    m = gmm_moment((alpha_1, phi_1), data)  # (n_obs, 3)
    S_hat = (m.T @ m) / len(data) # (3, 3)
    W1 = np.linalg.inv(S_hat) # Optimal weighting matrix for gmm calculation

    alpha_mle, phi_mle, sigma_mle = mle_minimization(data)
    alpha_gmm, phi_gmm = gmm_minimization(data, W1)

    results.append({
        "alpha_true": alpha_true,
        "phi_true": phi_true,
        "sigma_u_true": sigma_u,
        "alpha_mle": alpha_mle,
        "phi_mle": phi_mle,
        "sigma_u_mle": sigma_mle,
        "alpha_gmm": alpha_gmm,
        "phi_gmm": phi_gmm,
    })

  return pd.DataFrame(results)



if __name__ == "__main__":
  n_iter = 1000
  n_obs = 1000
  rng = np.random.default_rng(588)
  alpha_true = 0.75
  phi_true = 1.5
  sigma_u = 0.1
  strength_of_violation = 0.5 # Positive implies positive correlation of u and A

  data = simulation_4(n_iter, n_obs, alpha_true, phi_true, sigma_u, rng, strength_of_violation)

  data.to_csv("final_data_scenario4.csv", index=False)

  print("done")


