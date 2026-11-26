"""GMM estimation function for the Econ 588 firm-investment project."""
from scipy.optimize import minimize
import pandas as pd
import numpy as np

# Define objective function
def gmm_objective(params, data, W):
  alpha, phi = params

  A = data["A"].tonumpy(copy=True)
  s = data["s"].tonumpy(copy=True)
  Y = data["Y"].tonumpy(copy=True)

  epsilon = A**alpha - 1 + s - phi * Y

  g = np.column_stack((epsilon, A * epsilon, s * epsilon))
  g_bar = np.mean(g, axis=0)

  return g_bar @ W @ g_bar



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

def main():
  pass

if __name__ == "__main__":
   main()
