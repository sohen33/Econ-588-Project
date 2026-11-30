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

# Split into three tables (one for each parameter)
# Alpha
alpha_table = summary_table[summary_table['parameter'] == 'alpha']
alpha_table = alpha_table.pivot(index='estimator', columns='scenario', values=['bias', 'std_dev', 'median_abs_dev', 'median_abs_error'])
alpha_table.columns = [f"{metric}_scenario_{scenario}" for metric, scenario in alpha_table.columns]
alpha_table = alpha_table[['bias_scenario_1', 'std_dev_scenario_1', 'median_abs_dev_scenario_1', 'median_abs_error_scenario_1',
                          'bias_scenario_2', 'std_dev_scenario_2', 'median_abs_dev_scenario_2', 'median_abs_error_scenario_2',
                          'bias_scenario_3', 'std_dev_scenario_3', 'median_abs_dev_scenario_3', 'median_abs_error_scenario_3',
                          'bias_scenario_4', 'std_dev_scenario_4', 'median_abs_dev_scenario_4', 'median_abs_error_scenario_4',]]
alpha_table.to_csv("alpha_table.csv", index=True)
print(f"Alpha Table:\n {alpha_table.to_latex()}")

# Phi
phi_table = summary_table[summary_table['parameter'] == 'phi']
phi_table = phi_table.pivot(index='estimator', columns='scenario', values=['bias', 'std_dev', 'median_abs_dev', 'median_abs_error'])
phi_table.columns = [f"{metric}_scenario_{scenario}" for metric, scenario in phi_table.columns]
phi_table = phi_table[['bias_scenario_1', 'std_dev_scenario_1', 'median_abs_dev_scenario_1', 'median_abs_error_scenario_1',
                          'bias_scenario_2', 'std_dev_scenario_2', 'median_abs_dev_scenario_2', 'median_abs_error_scenario_2',
                          'bias_scenario_3', 'std_dev_scenario_3', 'median_abs_dev_scenario_3', 'median_abs_error_scenario_3',
                          'bias_scenario_4', 'std_dev_scenario_4', 'median_abs_dev_scenario_4', 'median_abs_error_scenario_4',]]
phi_table.to_csv("phi_table.csv", index=True)
print(f"Phi Table:\n {phi_table.to_latex()}")

# Beta1
beta1_table = summary_table[summary_table['parameter'] == 'beta1']
beta1_table = beta1_table.drop(['scenario', 'parameter'], axis=1)
beta1_table = beta1_table.reset_index(drop=True)
beta1_table.to_csv("beta1_table.csv", index=False)
print(f"Beta1 Table:\n {beta1_table.to_latex()}")