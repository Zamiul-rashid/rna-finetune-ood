"""Accuracy on the line: the rows of full and random_init (tested against each encoder's line) from the 2026-11-28
report (rnaft.report --analysis, extended/accuracy_on_the_line*.csv), both benchmarks, in one tidy file."""
import pandas as pd
R = "rna/results"
rows = []
for ds in ("bprna", "chanrg"):
    a = pd.read_csv(f"{R}/analysis_2026-11-28/{ds}/report/extended/accuracy_on_the_line.csv")
    f = pd.read_csv(f"{R}/analysis_2026-11-28/{ds}/report/extended/accuracy_on_the_line_fit.csv")
    a = a[a.arm.isin(["full", "random_init"])].merge(f[["model", "n_line_runs", "line_arms", "slope_probit", "r_probit"]], on="model")
    a.insert(0, "dataset", ds)
    a["below_line_95"] = a.ci_high_f1 < 0
    rows.append(a)
pd.concat(rows).to_csv(f"{R}/analysis_2026-11-28/aol_residuals.csv", index=False)
print(pd.concat(rows)[["dataset", "model", "arm", "n_runs", "mean_residual_f1", "ci_low_f1", "ci_high_f1", "below_line_95"]].round(3).to_string())
