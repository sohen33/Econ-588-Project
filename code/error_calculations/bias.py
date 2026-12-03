"""Summarize Monte Carlo performance and inference coverage."""

from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"

SCENARIOS = [
    (1, "Baseline", "final_data_scenario1.csv"),
    (2, "Financing constraint", "final_data_scenario2.csv"),
    (3, "Incorrect shock distribution", "final_data_scenario3.csv"),
    (4, "Conditional mean violation", "final_data_scenario4.csv"),
]

METRIC_ORDER = [
    "bias",
    "std_dev",
    "median_abs_dev",
    "median_abs_error",
    "avg_theoretical_se",
    "coverage",
]

METRIC_LABELS = {
    "bias": "Bias",
    "std_dev": "Std. dev.",
    "median_abs_dev": "Median abs. dev.",
    "median_abs_error": "Median abs. error",
    "avg_theoretical_se": "Avg. theoretical SE",
    "coverage": "Coverage",
}


def summarize(data, estimate_col, true_col, se_col, coverage_col):
    """Return Monte Carlo metrics for one estimator and parameter."""
    estimates = data[estimate_col]
    errors = estimates - data[true_col]

    return {
        "bias": errors.mean(),
        "std_dev": estimates.std(ddof=1),
        "median_abs_dev": (estimates - estimates.median()).abs().median(),
        "median_abs_error": errors.abs().median(),
        "avg_theoretical_se": data[se_col].mean(),
        "coverage": data[coverage_col].mean(),
    }


def require_columns(data, columns, filename):
    missing = sorted(set(columns) - set(data.columns))
    if missing:
        raise ValueError(
            f"{filename} is missing required columns: {', '.join(missing)}. "
            "Rerun the Monte Carlo simulations to save standard errors and "
            "coverage indicators before running bias.py."
        )


def make_alpha_phi_table():
    rows = []

    for scenario, label, filename in SCENARIOS:
        data = pd.read_csv(DATA_DIR / filename)

        for estimator, suffix in [("MLE", "mle"), ("GMM", "gmm")]:
            row = {"scenario": label, "estimator": estimator}

            for parameter in ["alpha", "phi"]:
                estimate_col = f"{parameter}_{suffix}"
                true_col = f"{parameter}_true"
                se_col = f"se_{parameter}_{suffix}"
                coverage_col = f"cover_{parameter}_{suffix}"

                require_columns(
                    data,
                    [estimate_col, true_col, se_col, coverage_col],
                    filename,
                )

                metrics = summarize(
                    data, estimate_col, true_col, se_col, coverage_col
                )
                row.update(
                    {f"{parameter}_{metric}": metrics[metric]
                     for metric in METRIC_ORDER}
                )

            rows.append(row)

    return pd.DataFrame(rows)


def make_beta1_table():
    filename = "final_data_scenario5.csv"
    data = pd.read_csv(DATA_DIR / filename)
    rows = []

    for estimator, suffix in [("MLE", "mle"), ("GMM", "gmm"), ("OLS", "ols")]:
        estimate_col = f"beta1_{suffix}"
        se_col = f"se_beta1_{suffix}"
        coverage_col = f"cover_beta1_{suffix}"

        require_columns(
            data,
            [estimate_col, "beta1_true", se_col, coverage_col],
            filename,
        )

        row = {
            "scenario": "Randomized subsidy",
            "estimator": estimator,
        }
        metrics = summarize(
            data, estimate_col, "beta1_true", se_col, coverage_col
        )
        row.update(metrics)
        rows.append(row)

    return pd.DataFrame(rows)


def write_latex_table(data, output_path, grouped_parameters):
    """Write a LaTeX table with grouped parameter headers."""
    if grouped_parameters:
        columns = [("", "Scenario"), ("", "Estimator")]
        for parameter, label in [("alpha", r"$\alpha$"), ("phi", r"$\phi$")]:
            columns.extend(
                (label, METRIC_LABELS[metric]) for metric in METRIC_ORDER
            )
        display = data.copy()
        display.columns = pd.MultiIndex.from_tuples(columns)
        caption = "Monte Carlo performance for alpha and phi"
        label = "tab:mc_alpha_phi"
    else:
        columns = [
            ("", "Scenario"),
            ("", "Estimator"),
            ("", "Bias"),
            ("", "Std. dev."),
            ("", "Median abs. dev."),
            ("", "Median abs. error"),
            ("", "Avg. theoretical SE"),
            ("", "Coverage"),
        ]
        display = data.copy()
        display.columns = pd.MultiIndex.from_tuples(columns)
        caption = "Monte Carlo performance for beta one"
        label = "tab:mc_beta1"

    latex = display.to_latex(
        index=False,
        multicolumn=True,
        multicolumn_format="c",
        escape=False,
        float_format="%.4f",
        caption=caption,
        label=label,
    )
    output_path.write_text(latex, encoding="utf-8")
    print(latex)


alpha_phi_table = make_alpha_phi_table()
beta1_table = make_beta1_table()

alpha_phi_table.to_csv(DATA_DIR / "summary_table.csv", index=False)
beta1_table.to_csv(DATA_DIR / "beta1_table.csv", index=False)

write_latex_table(
    alpha_phi_table,
    DATA_DIR / "alpha_phi_table.tex",
    grouped_parameters=True,
)
write_latex_table(
    beta1_table,
    DATA_DIR / "beta1_table.tex",
    grouped_parameters=False,
)
