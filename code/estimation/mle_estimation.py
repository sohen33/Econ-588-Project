"""MLE estimation function for the Econ 588 firm-investment project."""

from scipy.optimize import minimize
import pandas as pd
import numpy as np
import numdifftools as nd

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
  params_hat = [alpha, phi, sigma_u]
  hessian_nll = nd.Hessian(lambda params: mle_objective(params, data))(params_hat)
  cov_matrix = np.linalg.inv(hessian_nll)
  se_alpha, se_phi, se_sigma_u = np.sqrt(np.diag(cov_matrix))
  
  return alpha, phi, sigma_u, se_alpha, se_phi