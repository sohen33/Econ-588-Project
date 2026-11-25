####################################### Data Generation ###########################################
'This file will create the functions used for the various data generation processes'

############ Import Packages ###############
import numpy as np
import pandas as pd

############################# Generate Data for baseline specification #################################
def generate_1(n, alpha_true, phi_true, sigma_u, rng):
  'This function generates observed variables randomly with the assumed baseline model specification'
  'This data satisfies all assumptions for GMM and MLE'

  A = rng.uniform(0.8, 2, size=n)
  s = rng.uniform(0.0, 0.2, size=n)
  K = rng.uniform(1.0, 10.0, size=n)
  u = rng.normal(0.0, sigma_u, size=n)

  Y = (A**alpha_true - 1 + s - u) / phi_true
  I = K * Y

  data = pd.DataFrame({
    "A": A,
    "s": s,
    "K": K,
    "Y": Y,
    "I": I,
    "u_true": u,
})
  return data


################### Generate Data for model misspecification test ###############

def generate_2(n, alpha_true, phi_true, sigma_u, rng):
  'This function generates observed variables randomly with the base model specification and an additional constraint.'
  'Used to test model misspecification'

  A = rng.uniform(0.8, 2, size=n)
  s = rng.uniform(0.0, 0.3, size=n)
  K = rng.uniform(1.0, 10.0, size=n)
  u = rng.normal(0.0, sigma_u, size=n)
  b = rng.uniform(0.2, 1.0, size=n)

  B = b * K
  Y_unconstrained = (A**alpha_true - 1 + s - u) / phi_true
  Y_cap = B / ((1 - s) * K)

  Y = np.maximum(0, np.minimum(Y_cap, Y_unconstrained))

  constraint_binds = (Y_unconstrained > Y_cap).astype(int)
  percent_constrained = constraint_binds.mean()

  print(percent_constrained)

  I = K * Y

  data = pd.DataFrame({
    "A": A,
    "s": s,
    "K": K,
    "Y": Y,
    "I": I,
    "u_true": u,
    "B": B,
    "constraint_binds": constraint_binds,
})
  return data


############################# Generate Data for for incorrect MLE distribution assumption #################################
def generate_3(n, alpha_true, phi_true, sigma_u, rng):
  'This function generates observed variables randomly with the assumed baseline model specification'
  'This data violates MLEs normality assumption'

  A = rng.uniform(0.8, 2, size=n)
  s = rng.uniform(0.0, 0.2, size=n)
  K = rng.uniform(1.0, 10.0, size=n)

  df_t = 5 # degrees of freedom
  u = sigma_u * rng.standard_t(df_t, size=n) / np.sqrt(df_t / (df_t - 2)) # Scale to keep variance the same in order to isolate effect of distribution

  Y = (A**alpha_true - 1 + s - u) / phi_true
  I = K * Y

  data = pd.DataFrame({
    "A": A,
    "s": s,
    "K": K,
    "Y": Y,
    "I": I,
    "u_true": u,
})
  return data

###################### Generate Data for violation of MLE and GMM assumptions ############################
def generate_4(n, alpha_true, phi_true, sigma_u, rng, strength_of_violation):
  'This function generates observed variables randomly with the assumed baseline model specification'
  'This data violates MLEs normality assumption'

  A = rng.uniform(0.8, 2, size=n)
  s = rng.uniform(0.0, 0.2, size=n)
  K = rng.uniform(1.0, 10.0, size=n)

  epsilon = rng.normal(0.0, sigma_u, size=n)
  u = strength_of_violation * (A - 1.4) + epsilon # u has expected value zero overall, but not expectation zero conditional on A, s, K

  Y = (A**alpha_true - 1 + s - u) / phi_true
  I = K * Y

  data = pd.DataFrame({
    "A": A,
    "s": s,
    "K": K,
    "Y": Y,
    "I": I,
    "u_true": u,
})
  return data

########################## Generate Data for randomized experiment of subsidies on Investment/Capital ##############################
def generate_5(n, alpha_true, phi_true, sigma_u, rng, subsidy_size):
  'This function generates observed variables randomly with the assumed baseline model specification'
  'It also simulates exogenous variation in subsidies where the true causal effect on Y will be subsidy_size/phi '
  '(this is the mapping from structural parameter to causal effect of subsidy)'

  A = rng.uniform(0.8, 2, size=n)
  K = rng.uniform(1.0, 10.0, size=n)
  u = rng.normal(0.0, sigma_u, size=n)
  
  Treat = rng.binomial(1, 0.5, size=n)
  s = subsidy_size * Treat


  Y = (A**alpha_true - 1 + s - u) / phi_true
  I = K * Y

  data = pd.DataFrame({
    "A": A,
    "s": s,
    "K": K,
    "Y": Y,
    "I": I,
    "u_true": u,
    "T": Treat,
})
  return data



if __name__ == "__main__":
  rng = np.random.default_rng(588)
  alpha_true = 0.75
  phi_true = 1.5
  sigma_u = 0.1
  data = generate_2(10_000, alpha_true, phi_true, sigma_u, rng)
