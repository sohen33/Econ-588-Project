"""GMM estimation function for the Econ 588 firm-investment project."""
from scipy.optimize import minimize
import pandas as pd
import numpy as np

# Moment conditions function
def gmm_moment(params, data):
  alpha, phi = params

  A = data["A"].to_numpy(copy=True)
  s = data["s"].to_numpy(copy=True)
  Y = data["Y"].to_numpy(copy=True)

  epsilon = A**alpha - 1 + s - phi * Y

  m = np.column_stack((epsilon, A * epsilon, s * epsilon))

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

    alpha, phi = result.x
    return alpha, phi
