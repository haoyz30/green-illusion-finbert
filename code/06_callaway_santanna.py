"""
06_callaway_santanna.py
========================
Callaway & Sant'Anna (2021) heterogeneous-treatment-effects DID.

Why this matters:
    Standard staggered TWFE DID is biased when treatment effects vary
    across cohorts or over time (Goodman-Bacon 2021; de Chaisemartin &
    D'Haultfoeuille 2020; Borusyak, Jaravel & Spiess 2024).

The CS (2021) estimator computes group-time average treatment effects
ATT(g, t) for each treatment cohort g and time t, then aggregates them
into the parameter of interest with proper weights.

We use the `differences` Python package (an R `did` package port).

Output: results/tables/cs_did.csv  +  event-study figure
"""

from pathlib import Path
import pandas as pd
import numpy as np

# `differences` is the Python implementation of CS (2021)
# Install: pip install differences
from differences import ATTgt

DATA_DIR    = Path("data")
RESULTS_DIR = Path("results/tables")
FIG_DIR     = Path("results/figures")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)


def main():
    df = pd.read_parquet(DATA_DIR / "panel_main.parquet")

    # CS estimator needs:  unit id, time, treatment-cohort year (0 if never-treated)
    df["cohort_g"] = df.groupby("stkcd")["AI_treat_year"].transform("first")
    df["cohort_g"] = df["cohort_g"].fillna(0).astype(int)

    estimator = ATTgt(
        data         = df,
        cohort_name  = "cohort_g",
        time_name    = "year",
        unit_name    = "stkcd",
        outcome_name = "GW",
        control_group = "never_treated",   # alt: "not_yet_treated"
        anticipation = 0,
        base_period  = "varying",
    )

    estimator.fit(
        formula = "GW ~ Size + LEV + ROA + Growth + SOE",
        n_jobs  = -1,
        boot_iterations = 1000,
    )

    # ATT(g,t): each cohort × each post-treatment year
    att_gt = estimator.att_gt
    att_gt.to_csv(RESULTS_DIR / "cs_att_gt.csv")

    # Aggregated event-study coefficients
    es = estimator.aggregate("event")
    es.to_csv(RESULTS_DIR / "cs_event_study.csv")
    print("Event-study aggregated ATT:")
    print(es)

    # Overall ATT
    overall = estimator.aggregate("simple")
    print(f"\nOverall ATT = {overall.iloc[0]['att']:+.4f} (SE = {overall.iloc[0]['se']:.4f})")
    overall.to_csv(RESULTS_DIR / "cs_overall_att.csv")

    # Plot event study
    estimator.plot(level="event", save_path=FIG_DIR / "cs_event_study.png")
    print(f"[OK] Figure → {FIG_DIR / 'cs_event_study.png'}")


if __name__ == "__main__":
    main()
