"""
10_dml_robustness.py
=====================
Double Machine Learning (Chernozhukov et al. 2018) as a model-free robustness
check on the AI policy → greenwashing causal estimate.

Procedure
---------
1. Use Random Forests as nuisance learners to predict:
       AI  ~  X       (treatment-on-controls)
       GW  ~  X       (outcome-on-controls)
2. Compute residuals  ẽ_AI  and  ẽ_GW
3. Regress  ẽ_GW = θ · ẽ_AI + ν   to recover the causal estimate
4. Cross-fitting (5-fold) to avoid overfitting bias

This is a non-parametric alternative to the linear DID specification:
if the DML estimate is similar to the DID coefficient, the linear functional
form is not driving our result.

Output: results/tables/dml_results.csv
"""

from pathlib import Path
import pandas as pd
import numpy as np
from doubleml import DoubleMLData, DoubleMLPLR
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier

DATA_DIR    = Path("data")
RESULTS_DIR = Path("results/tables")


def main():
    df = pd.read_parquet(DATA_DIR / "panel_main.parquet")
    df = df.dropna(subset=["GW", "AI"])

    controls = ["Size", "LEV", "ROA", "Growth", "Age", "SOE", "Board",
                "Indep", "Tobin_Q", "City_GDP", "City_Pop", "City_Industry"]

    dml_data = DoubleMLData(df,
                            y_col="GW",
                            d_cols="AI",
                            x_cols=controls)

    # PLR (Partial Linear Regression) — appropriate for binary treatment
    rf_y = RandomForestRegressor(n_estimators=500, max_depth=8, n_jobs=-1, random_state=42)
    rf_t = RandomForestClassifier(n_estimators=500, max_depth=8, n_jobs=-1, random_state=42)

    dml_plr = DoubleMLPLR(dml_data,
                          ml_l=rf_y,
                          ml_m=rf_t,
                          n_folds=5,
                          n_rep=5)
    dml_plr.fit()

    print(dml_plr.summary)

    out = {
        "DML_coef":         dml_plr.coef[0],
        "DML_se":           dml_plr.se[0],
        "DML_t":            dml_plr.t_stat[0],
        "DML_pval":         dml_plr.pval[0],
        "n":                int(dml_plr._dml_data.n_obs),
    }
    pd.Series(out).to_csv(RESULTS_DIR / "dml_results.csv")
    print(f"[OK] {RESULTS_DIR / 'dml_results.csv'}")


if __name__ == "__main__":
    main()
