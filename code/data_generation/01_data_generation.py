"""Data-generation functions for the Econ 588 firm-investment project."""

import numpy as np
import pandas as pd


# Baseline specification
def generate_1(n, alpha_true, phi_true, sigma_u, rng):
    """Generate a sample under the baseline normal-shock specification.

    Draws productivity, subsidies, capital, and a normally distributed shock,
    then computes investment relative to capital and investment itself.
    The true shock is retained for simulation diagnostics.
    """
    A = rng.uniform(0.8, 2, size=n)
    s = rng.uniform(0.0, 0.2, size=n)
    K = rng.uniform(1.0, 10.0, size=n)
    u = rng.normal(0.0, sigma_u, size=n)

    Y = (A**alpha_true - 1 + s - u) / phi_true
    I = K * Y

    data = pd.DataFrame(
        {
            "A": A,
            "s": s,
            "K": K,
            "Y": Y,
            "I": I,
            "u_true": u,
        }
    )
    return data


# Financing-constraint misspecification
def generate_2(n, alpha_true, phi_true, sigma_u, rng):
    """Generate observations with nonnegative investment and a financing cap.

    The financing-cap binding indicator is returned with the simulated data.
    The printed constrained share is a fraction between zero and one.
    """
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

    data = pd.DataFrame(
        {
            "A": A,
            "s": s,
            "K": K,
            "Y": Y,
            "I": I,
            "u_true": u,
            "B": B,
            "constraint_binds": constraint_binds,
        }
    )
    return data


# Non-normal shock specification
def generate_3(n, alpha_true, phi_true, sigma_u, rng):
    """Generate observations with a variance-standardized Student t shock.

    The t-distributed shock preserves a zero conditional mean and variance
    sigma_u squared, while violating the MLE's normality assumption.
    """
    A = rng.uniform(0.8, 2, size=n)
    s = rng.uniform(0.0, 0.2, size=n)
    K = rng.uniform(1.0, 10.0, size=n)

    df_t = 5  # degrees of freedom
    # Scale to preserve the shock variance and isolate the distribution change.
    u = (
        sigma_u
        * rng.standard_t(df_t, size=n)
        / np.sqrt(df_t / (df_t - 2))
    )

    Y = (A**alpha_true - 1 + s - u) / phi_true
    I = K * Y

    data = pd.DataFrame(
        {
            "A": A,
            "s": s,
            "K": K,
            "Y": Y,
            "I": I,
            "u_true": u,
        }
    )
    return data


# Conditional-mean / exogeneity violation
def generate_4(n, alpha_true, phi_true, sigma_u, rng, strength_of_violation):
    """Generate observations with a productivity-dependent shock mean.

    Because productivity is centered at 1.4, the shock has mean zero overall
    but a nonzero conditional mean given productivity. Conditional normality
    and variance are preserved, but the zero conditional-mean assumption fails.
    """
    A = rng.uniform(0.8, 2, size=n)
    s = rng.uniform(0.0, 0.2, size=n)
    K = rng.uniform(1.0, 10.0, size=n)

    epsilon = rng.normal(0.0, sigma_u, size=n)
    u = strength_of_violation * (A - 1.4) + epsilon  # u has expected value zero overall, but not expectation zero conditional on A, s, K

    Y = (A**alpha_true - 1 + s - u) / phi_true
    I = K * Y

    data = pd.DataFrame(
        {
            "A": A,
            "s": s,
            "K": K,
            "Y": Y,
            "I": I,
            "u_true": u,
        }
    )
    return data


# Randomized subsidy experiment
def generate_5(n, alpha_true, phi_true, sigma_u, rng, subsidy_size):
    """Generate observations under randomized assignment to an investment subsidy.

    The outcome equation implies a treatment effect of subsidy_size / phi_true
    on Y, investment relative to capital.
    """
    A = rng.uniform(0.8, 2, size=n)
    K = rng.uniform(1.0, 10.0, size=n)
    u = rng.normal(0.0, sigma_u, size=n)

    Treat = rng.binomial(1, 0.5, size=n)
    s = subsidy_size * Treat

    Y = (A**alpha_true - 1 + s - u) / phi_true
    I = K * Y

    data = pd.DataFrame(
        {
            "A": A,
            "s": s,
            "K": K,
            "Y": Y,
            "I": I,
            "u_true": u,
            "T": Treat,
        }
    )
    return data


if __name__ == "__main__":
    rng = np.random.default_rng(588)
    alpha_true = 0.75
    phi_true = 1.5
    sigma_u = 0.1
    data = generate_2(10_000, alpha_true, phi_true, sigma_u, rng)
