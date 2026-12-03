"""MLE estimation function for the Econ 588 firm-investment project."""

from scipy.optimize import minimize
import pandas as pd
import numpy as np
import numdifftools as nd
from data_generation.data_generation import generate_1, generate_2, generate_3, generate_4, generate_5

# Define MLE objective function
def mle_objective(params, data):
  alpha, phi, sigma_u = params

  A = data["A"].to_numpy(copy=True)
  s = data["s"].to_numpy(copy=True)
  Y = data["Y"].to_numpy(copy=True)

  # Define normal pdf of Y (I/K)
  mean = (A**alpha - 1 + s) / phi
  var = sigma_u**2 / phi**2
  log_pdf = (-0.5 * np.log(2 * np.pi * var) - (Y - mean)**2 / (2 * var))
  log_likelihood = np.sum(log_pdf)

  return -log_likelihood



# Minimize the negative MLE log likelihood
def mle_minimization(data):
  start = np.array([0.5, 0.5, 0.5])
  bounds = [(1e-8, None), (1e-8, None), (1e-8, None)]  # alpha > 0, phi > 0, sigma_u > 0

  result = minimize(
      mle_objective,
      x0=start,
      args=(data,),
      method="L-BFGS-B",
      bounds=bounds,
  )

  if not result.success:
      raise RuntimeError(result.message)

  alpha, phi, sigma_u = result.x

  # Calculate the standard errors for the estimate under assumptions being met (-H^-1)
  A = data["A"].to_numpy(copy=True)
  s = data["s"].to_numpy(copy=True)
  Y = data["Y"].to_numpy(copy=True)
  n_obs = len(data)

  q = A**alpha - 1 + s - phi * Y
  a = A**alpha * np.log(A)
  b = A**alpha * np.log(A)**2

# Hessian of -log-likelihood (in notes the hessian of the log-likelihood is written so must negate it, here we dont need to). 
# Using analytic hessian because numerical method was giving incorrect value for 2,2 entry (sigma u, sigma_u)
  hessian = np.array([  

      [
          np.sum(a**2 + q * b) / sigma_u**2,
          -np.sum(a * Y) / sigma_u**2,
          -2 * np.sum(q * a) / sigma_u**3,
      ],
      [
          -np.sum(a * Y) / sigma_u**2,
          n_obs / phi**2 + np.sum(Y**2) / sigma_u**2,
          2 * np.sum(q * Y) / sigma_u**3,
      ],
      [
          -2 * np.sum(q * a) / sigma_u**3,
          2 * np.sum(q * Y) / sigma_u**3,
          -n_obs / sigma_u**2 + 3 * np.sum(q**2) / sigma_u**4,
      ],
  ])

  H_hat = 1/n_obs * hessian # H-hat
  V = np.linalg.inv(H_hat) # Save original covariance matrix for the delta method
  cov_matrix = V / n_obs
  se_alpha, se_phi, se_sigma_u = np.sqrt(np.diag(cov_matrix))

  return alpha, phi, sigma_u, se_alpha, se_phi, V[1, 1]


