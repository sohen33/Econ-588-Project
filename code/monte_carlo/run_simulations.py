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
    alpha_1, phi_1, _, _ = gmm_minimization(data, W0)

    # Calculate the moment covariance at the first-step estimates
    m = gmm_moment((alpha_1, phi_1), data)  # (n_obs, 3)
    S_hat = (m.T @ m) / len(data) # (3, 3)
    W1 = np.linalg.inv(S_hat)

    alpha_mle, phi_mle, sigma_mle, se_alpha_mle, se_phi_mle = mle_minimization(data)
    alpha_gmm, phi_gmm, se_alpha_gmm, se_phi_gmm = gmm_minimization(data, W1)

    results.append({
        "alpha_true": alpha_true,
        "phi_true": phi_true,
        "sigma_u_true": sigma_u,

        "alpha_mle": alpha_mle,
        "se_alpha_mle": se_alpha_mle,
        "phi_mle": phi_mle,
        "se_phi_mle": se_phi_mle,
        "sigma_u_mle": sigma_mle,

        "alpha_gmm": alpha_gmm,
        "se_alpha_gmm": se_alpha_gmm,
        "phi_gmm": phi_gmm,
        "se_phi_gmm": se_phi_gmm,
    })

  results = pd.DataFrame(results)
  results["lb_alpha_mle"] = results["alpha_mle"] - 1.96 * results["se_alpha_mle"]
  results["ub_alpha_mle"] = results["alpha_mle"] + 1.96 * results["se_alpha_mle"]
  results["cover_alpha_mle"] = (results["alpha_true"] > results["lb_alpha_mle"]) & (results["alpha_true"] < results["ub_alpha_mle"])
  results["lb_phi_mle"] = results["phi_mle"] - 1.96 * results["se_phi_mle"]
  results["ub_phi_mle"] = results["phi_mle"] + 1.96 * results["se_phi_mle"]
  results["cover_phi_mle"] = (results["phi_true"] > results["lb_phi_mle"]) & (results["phi_true"] < results["ub_phi_mle"])

  results["lb_alpha_gmm"] = results["alpha_gmm"] - 1.96 * results["se_alpha_gmm"]
  results["ub_alpha_gmm"] = results["alpha_gmm"] + 1.96 * results["se_alpha_gmm"]
  results["cover_alpha_gmm"] = (results["alpha_true"] > results["lb_alpha_gmm"]) & (results["alpha_true"] < results["ub_alpha_gmm"])
  results["lb_phi_gmm"] = results["phi_gmm"] - 1.96 * results["se_phi_gmm"]
  results["ub_phi_gmm"] = results["phi_gmm"] + 1.96 * results["se_phi_gmm"]
  results["cover_phi_gmm"] = (results["phi_true"] > results["lb_phi_gmm"]) & (results["phi_true"] < results["ub_phi_gmm"])

  return results


# Scenario 2
def simulation_2(n_obs, n_iter, alpha_true, phi_true, sigma_u, rng):
  results = []

  for _ in range(n_iter):
    data = generate_2(n_obs, alpha_true, phi_true, sigma_u, rng)

    # Set first weighting matrix as the identity matrix
    W0 = np.eye(3)
    alpha_1, phi_1, _, _ = gmm_minimization(data, W0)

    # Calculate the moment covariance at the first-step estimates
    m = gmm_moment((alpha_1, phi_1), data)  # (n_obs, 3)
    S_hat = (m.T @ m) / len(data) # (3, 3)
    W1 = np.linalg.inv(S_hat)

    alpha_mle, phi_mle, sigma_mle, se_alpha_mle, se_phi_mle = mle_minimization(data)
    alpha_gmm, phi_gmm, se_alpha_gmm, se_phi_gmm = gmm_minimization(data, W1)

    results.append({
        "alpha_true": alpha_true,
        "phi_true": phi_true,
        "sigma_u_true": sigma_u,

        "alpha_mle": alpha_mle,
        "se_alpha_mle": se_alpha_mle,
        "phi_mle": phi_mle,
        "se_phi_mle": se_phi_mle,
        "sigma_u_mle": sigma_mle,

        "alpha_gmm": alpha_gmm,
        "se_alpha_gmm": se_alpha_gmm,
        "phi_gmm": phi_gmm,
        "se_phi_gmm": se_phi_gmm,
    })

  results = pd.DataFrame(results)
  results["lb_alpha_mle"] = results["alpha_mle"] - 1.96 * results["se_alpha_mle"]
  results["ub_alpha_mle"] = results["alpha_mle"] + 1.96 * results["se_alpha_mle"]
  results["cover_alpha_mle"] = (results["alpha_true"] > results["lb_alpha_mle"]) & (results["alpha_true"] < results["ub_alpha_mle"])
  results["lb_phi_mle"] = results["phi_mle"] - 1.96 * results["se_phi_mle"]
  results["ub_phi_mle"] = results["phi_mle"] + 1.96 * results["se_phi_mle"]
  results["cover_phi_mle"] = (results["phi_true"] > results["lb_phi_mle"]) & (results["phi_true"] < results["ub_phi_mle"])

  results["lb_alpha_gmm"] = results["alpha_gmm"] - 1.96 * results["se_alpha_gmm"]
  results["ub_alpha_gmm"] = results["alpha_gmm"] + 1.96 * results["se_alpha_gmm"]
  results["cover_alpha_gmm"] = (results["alpha_true"] > results["lb_alpha_gmm"]) & (results["alpha_true"] < results["ub_alpha_gmm"])
  results["lb_phi_gmm"] = results["phi_gmm"] - 1.96 * results["se_phi_gmm"]
  results["ub_phi_gmm"] = results["phi_gmm"] + 1.96 * results["se_phi_gmm"]
  results["cover_phi_gmm"] = (results["phi_true"] > results["lb_phi_gmm"]) & (results["phi_true"] < results["ub_phi_gmm"])

  return results


# Scenario 3
def simulation_3(n_obs, n_iter, alpha_true, phi_true, sigma_u, rng):
  results = []

  for _ in range(n_iter):
    data = generate_3(n_obs, alpha_true, phi_true, sigma_u, rng)

    # Set first weighting matrix as the identity matrix
    W0 = np.eye(3)
    alpha_1, phi_1, _, _ = gmm_minimization(data, W0)

    # Calculate the moment covariance at the first-step estimates
    m = gmm_moment((alpha_1, phi_1), data)  # (n_obs, 3)
    S_hat = (m.T @ m) / len(data) # (3, 3)
    W1 = np.linalg.inv(S_hat) # Optimal weighting matrix for gmm calculation

    alpha_mle, phi_mle, sigma_mle, se_alpha_mle, se_phi_mle = mle_minimization(data)
    alpha_gmm, phi_gmm, se_alpha_gmm, se_phi_gmm = gmm_minimization(data, W1)

    results.append({
        "alpha_true": alpha_true,
        "phi_true": phi_true,
        "sigma_u_true": sigma_u,

        "alpha_mle": alpha_mle,
        "se_alpha_mle": se_alpha_mle,
        "phi_mle": phi_mle,
        "se_phi_mle": se_phi_mle,
        "sigma_u_mle": sigma_mle,

        "alpha_gmm": alpha_gmm,
        "se_alpha_gmm": se_alpha_gmm,
        "phi_gmm": phi_gmm,
        "se_phi_gmm": se_phi_gmm,
    })

  results = pd.DataFrame(results)
  results["lb_alpha_mle"] = results["alpha_mle"] - 1.96 * results["se_alpha_mle"]
  results["ub_alpha_mle"] = results["alpha_mle"] + 1.96 * results["se_alpha_mle"]
  results["cover_alpha_mle"] = (results["alpha_true"] > results["lb_alpha_mle"]) & (results["alpha_true"] < results["ub_alpha_mle"])
  results["lb_phi_mle"] = results["phi_mle"] - 1.96 * results["se_phi_mle"]
  results["ub_phi_mle"] = results["phi_mle"] + 1.96 * results["se_phi_mle"]
  results["cover_phi_mle"] = (results["phi_true"] > results["lb_phi_mle"]) & (results["phi_true"] < results["ub_phi_mle"])

  results["lb_alpha_gmm"] = results["alpha_gmm"] - 1.96 * results["se_alpha_gmm"]
  results["ub_alpha_gmm"] = results["alpha_gmm"] + 1.96 * results["se_alpha_gmm"]
  results["cover_alpha_gmm"] = (results["alpha_true"] > results["lb_alpha_gmm"]) & (results["alpha_true"] < results["ub_alpha_gmm"])
  results["lb_phi_gmm"] = results["phi_gmm"] - 1.96 * results["se_phi_gmm"]
  results["ub_phi_gmm"] = results["phi_gmm"] + 1.96 * results["se_phi_gmm"]
  results["cover_phi_gmm"] = (results["phi_true"] > results["lb_phi_gmm"]) & (results["phi_true"] < results["ub_phi_gmm"])

  return results



# Scenario 4
def simulation_4(n_obs, n_iter, alpha_true, phi_true, sigma_u, rng, strength_of_violation):
  results = []

  for _ in range(n_iter):
    data = generate_4(n_obs, alpha_true, phi_true, sigma_u, rng, strength_of_violation)

    # Set first weighting matrix as the identity matrix
    W0 = np.eye(3)
    alpha_1, phi_1, _, _ = gmm_minimization(data, W0)

    # Calculate the moment covariance at the first-step estimates
    m = gmm_moment((alpha_1, phi_1), data)  # (n_obs, 3)
    S_hat = (m.T @ m) / len(data) # (3, 3)
    W1 = np.linalg.inv(S_hat) # Optimal weighting matrix for gmm calculation

    alpha_mle, phi_mle, sigma_mle, se_alpha_mle, se_phi_mle = mle_minimization(data)
    alpha_gmm, phi_gmm, se_alpha_gmm, se_phi_gmm = gmm_minimization(data, W1)

    results.append({
        "alpha_true": alpha_true,
        "phi_true": phi_true,
        "sigma_u_true": sigma_u,

        "alpha_mle": alpha_mle,
        "se_alpha_mle": se_alpha_mle,
        "phi_mle": phi_mle,
        "se_phi_mle": se_phi_mle,
        "sigma_u_mle": sigma_mle,

        "alpha_gmm": alpha_gmm,
        "se_alpha_gmm": se_alpha_gmm,
        "phi_gmm": phi_gmm,
        "se_phi_gmm": se_phi_gmm,
    })

  results = pd.DataFrame(results)
  results["lb_alpha_mle"] = results["alpha_mle"] - 1.96 * results["se_alpha_mle"]
  results["ub_alpha_mle"] = results["alpha_mle"] + 1.96 * results["se_alpha_mle"]
  results["cover_alpha_mle"] = (results["alpha_true"] > results["lb_alpha_mle"]) & (results["alpha_true"] < results["ub_alpha_mle"])
  results["lb_phi_mle"] = results["phi_mle"] - 1.96 * results["se_phi_mle"]
  results["ub_phi_mle"] = results["phi_mle"] + 1.96 * results["se_phi_mle"]
  results["cover_phi_mle"] = (results["phi_true"] > results["lb_phi_mle"]) & (results["phi_true"] < results["ub_phi_mle"])

  results["lb_alpha_gmm"] = results["alpha_gmm"] - 1.96 * results["se_alpha_gmm"]
  results["ub_alpha_gmm"] = results["alpha_gmm"] + 1.96 * results["se_alpha_gmm"]
  results["cover_alpha_gmm"] = (results["alpha_true"] > results["lb_alpha_gmm"]) & (results["alpha_true"] < results["ub_alpha_gmm"])
  results["lb_phi_gmm"] = results["phi_gmm"] - 1.96 * results["se_phi_gmm"]
  results["ub_phi_gmm"] = results["phi_gmm"] + 1.96 * results["se_phi_gmm"]
  results["cover_phi_gmm"] = (results["phi_true"] > results["lb_phi_gmm"]) & (results["phi_true"] < results["ub_phi_gmm"])

  return results



# Scenario 5
def simulation_5(n_obs, n_iter, alpha_true, phi_true, sigma_u, rng, size_of_subsidy):
  results = []

  for _ in range(n_iter):
    data = generate_5(n_obs, alpha_true, phi_true, sigma_u, rng, size_of_subsidy)

    # Set first weighting matrix as the identity matrix
    W0 = np.eye(3)
    alpha_1, phi_1, _, _ = gmm_minimization(data, W0)

    # Calculate the moment covariance at the first-step estimates
    m = gmm_moment((alpha_1, phi_1), data)  # (n_obs, 3)
    S_hat = (m.T @ m) / len(data) # (3, 3)
    W1 = np.linalg.inv(S_hat) # Optimal weighting matrix for gmm calculation

    alpha_mle, phi_mle, sigma_mle, se_alpha_mle, se_phi_mle = mle_minimization(data)
    alpha_gmm, phi_gmm, se_alpha_gmm, se_phi_gmm = gmm_minimization(data, W1)

    # Calculate OLS coefficient
    X = data["T"].to_numpy()
    X = np.column_stack([np.ones(X.shape[0]), X])
    Y = data["Y"].to_numpy()

    beta = (np.linalg.inv(X.T @ X)) @ (X.T @ Y)
    beta_1 = beta[1]

    results.append({
        "alpha_true": alpha_true,
        "phi_true": phi_true,
        "sigma_u_true": sigma_u,
        "alpha_mle": alpha_mle,
        "se_alpha_mle": se_alpha_mle,
        "phi_mle": phi_mle,
        "se_phi_mle": se_phi_mle,
        "sigma_u_mle": sigma_mle,
        "alpha_gmm": alpha_gmm,
        "se_alpha_gmm": se_alpha_gmm,
        "phi_gmm": phi_gmm,
        "se_phi_gmm": se_phi_gmm,
        "beta1_ols": beta_1,
    })

  results = pd.DataFrame(results)
  results['beta1_gmm'] = size_of_subsidy / results['phi_gmm']
  results['beta1_mle'] = size_of_subsidy / results['phi_mle']
  results['beta1_true'] = size_of_subsidy / results['phi_true']

  return results





if __name__ == "__main__":
  n_iter = 1000
  n_obs = 1000
  rng = np.random.default_rng(588)
  alpha_true = 0.75
  phi_true = 1.5
  sigma_u = 0.1
  strength_of_violation = 0.5 # Scenario 4: Positive implies positive correlation of u and A
  size_of_subsidy = 0.2

  # data = simulation_5(n_obs, n_iter, alpha_true, phi_true, sigma_u, rng, size_of_subsidy)
  data = simulation_2(n_obs, n_iter, alpha_true, phi_true, sigma_u, rng)

  data.to_csv(r"C:\Users\soren\HW\Fall 2026\Econ 588\Project\Econ-588-Project\data\final_data_scenario2.csv", index=False)

  print("done")


