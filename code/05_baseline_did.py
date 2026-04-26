"""
05_baseline_did.py
===================
Two-way fixed-effects staggered DID:
    GW_{i,t}  =  α_i + γ_t + β · AI_{c(i),t} + δ · X_{i,t} + ε_{i,t}

where AI_{c(i),t} = 1 if firm i's HQ city c is a designated AI Pilot Zone in year t.

Output: results/tables/baseline_did.csv
"""

from pathlib import Path
import pandas as pd
import statsmodels.api as sm
from linearmodels.panel import PanelOLS

DATA_DIR    = Path("data")
RESULTS_DIR = Path("results/tables")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def main():
    df = pd.read_parquet(DATA_DIR / "panel_main.parquet")
    df = df.set_index(["stkcd", "year"])
    print(f"[INFO] N = {len(df):,}; firms = {df.index.get_level_values(0).nunique():,}")

    controls = ["Size", "LEV", "ROA", "Growth", "Age", "SOE", "Board", "Indep", "Tobin_Q"]

    # Two-way FE
    fit = PanelOLS(
        dependent = df["GW"],
        exog      = sm.add_constant(df[["AI"] + controls]),
        entity_effects = True,
        time_effects   = True,
        check_rank = False,
    ).fit(cov_type="clustered", cluster_entity=True)
    print(fit)

    # Save
    out = pd.DataFrame({
        "coef":   fit.params,
        "se":     fit.std_errors,
        "t":      fit.tstats,
        "p":      fit.pvalues,
    })
    out.to_csv(RESULTS_DIR / "baseline_did.csv")
    print(f"[OK] {RESULTS_DIR / 'baseline_did.csv'}")


if __name__ == "__main__":
    main()
