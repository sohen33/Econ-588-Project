import numpy as np
import pandas as pd

table = []

def add_metrics(data, scenario, estimator, parameter, estimate_col, true_col):
    estimates = data[estimate_col].to_numpy()
    true_values = data[true_col].to_numpy()
    errors = estimates - true_values

    table.append({
        "scenario": scenario,
        "estimator": estimator,
        "parameter": parameter,
        "bias": np.mean(errors),
        "std_dev": np.std(estimates, ddof=1),
        "median_abs_dev": np.median(np.abs(estimates - np.median(estimates))),
        "median_abs_error": np.median(np.abs(errors)),
    })

# Scenario 1
data = pd.read_csv(r"data/final_data_scenario1.csv")
add_metrics(data, 1, "MLE", "alpha", "alpha_mle", "alpha_true")
add_metrics(data, 1, "MLE", "phi",   "phi_mle",   "phi_true")
add_metrics(data, 1, "GMM", "alpha", "alpha_gmm", "alpha_true")
add_metrics(data, 1, "GMM", "phi",   "phi_gmm",   "phi_true")

# Scenario 2
data = pd.read_csv(r"data/final_data_scenario2.csv")
add_metrics(data, 2, "MLE", "alpha", "alpha_mle", "alpha_true")
add_metrics(data, 2, "MLE", "phi",   "phi_mle",   "phi_true")
add_metrics(data, 2, "GMM", "alpha", "alpha_gmm", "alpha_true")
add_metrics(data, 2, "GMM", "phi",   "phi_gmm",   "phi_true")

# Scenario 3
data = pd.read_csv(r"data/final_data_scenario3.csv")
add_metrics(data, 3, "MLE", "alpha", "alpha_mle", "alpha_true")
add_metrics(data, 3, "MLE", "phi",   "phi_mle",   "phi_true")
add_metrics(data, 3, "GMM", "alpha", "alpha_gmm", "alpha_true")
add_metrics(data, 3, "GMM", "phi",   "phi_gmm",   "phi_true")

# Scenario 4
data = pd.read_csv(r"data/final_data_scenario4.csv")
add_metrics(data, 4, "MLE", "alpha", "alpha_mle", "alpha_true")
add_metrics(data, 4, "MLE", "phi",   "phi_mle",   "phi_true")
add_metrics(data, 4, "GMM", "alpha", "alpha_gmm", "alpha_true")
add_metrics(data, 4, "GMM", "phi",   "phi_gmm",   "phi_true")

# Scenario 5
data = pd.read_csv(r"data/final_data_scenario5.csv")
add_metrics(data, 5, "MLE", "beta1", "beta1_mle", "beta1_true")
add_metrics(data, 5, "GMM", "beta1", "beta1_gmm", "beta1_true")
add_metrics(data, 5, "OLS", "beta1", "beta1_ols", "beta1_true")

summary_table = pd.DataFrame(table)

summary_table.to_csv("summary_table.csv", index=False)