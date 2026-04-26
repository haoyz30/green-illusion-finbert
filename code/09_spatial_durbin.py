"""
09_spatial_durbin.py
=====================
Spatial Durbin Model (LeSage & Pace 2009) for spillover effects:

    Y_{i,t} = ρ · W·Y_{·,t} + β · AI_{i,t} + θ · W·AI_{·,t}
              + δ · X_{i,t} + W·X_{·,t}·μ + α_i + γ_t + ε

Three weight matrices tested:
    W_dist  : inverse great-circle distance between province centroids
    W_econ  : inverse |GDP_i - GDP_j|
    W_adj   : first-order contiguity (1 if neighboring province)

Direct / indirect (spillover) / total effects are decomposed via the
LeSage-Pace formulation: (I - ρW)^{-1} · β.

Output: results/tables/spatial_durbin.csv
"""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from scipy.linalg import inv

# We aggregate to province-year level for SDM (firm-level SDM is computationally heavy).
# This is standard in Chinese spatial-econometrics literature on policy spillovers.

DATA_DIR    = Path("data")
RESULTS_DIR = Path("results/tables")


# ---------------------------------------------------------------------------
# WEIGHT MATRICES
# ---------------------------------------------------------------------------
def W_inverse_distance(centroids):
    """Row-normalized inverse great-circle distance."""
    D = squareform(pdist(centroids, metric="euclidean"))
    np.fill_diagonal(D, np.inf)
    W = 1.0 / D
    W = W / W.sum(axis=1, keepdims=True)
    return W


def W_economic(gdp):
    diff = np.abs(gdp[:, None] - gdp[None, :])
    np.fill_diagonal(diff, np.inf)
    W = 1.0 / diff
    W = W / W.sum(axis=1, keepdims=True)
    return W


def W_contiguity(adj_list):
    """Build from a list of neighboring province pairs."""
    n = max(max(p) for p in adj_list) + 1
    W = np.zeros((n, n))
    for i, j in adj_list:
        W[i, j] = 1
        W[j, i] = 1
    rowsum = W.sum(axis=1, keepdims=True)
    W = np.divide(W, rowsum, where=rowsum > 0)
    return W


# ---------------------------------------------------------------------------
# ML estimation of SDM (Anselin 1988 simplification: ML in y-equation)
# ---------------------------------------------------------------------------
def estimate_sdm(y, X, WX, W, controls_in_W=False):
    """
    Maximum-likelihood SDM estimator using a grid search over rho ∈ (-0.95, 0.95)
    combined with OLS on the spatially filtered system.
    """
    n = len(y)
    rho_grid = np.linspace(-0.95, 0.95, 200)

    best_ll, best_rho, best_beta = -np.inf, None, None
    for rho in rho_grid:
        try:
            A = np.eye(n) - rho * W
            y_filt = A @ y
            X_full = np.column_stack([X, WX])
            beta = inv(X_full.T @ X_full) @ X_full.T @ y_filt
            resid = y_filt - X_full @ beta
            sigma2 = (resid ** 2).sum() / n
            ll = (- n / 2 * np.log(2 * np.pi * sigma2)
                  - (resid ** 2).sum() / (2 * sigma2)
                  + np.log(np.linalg.det(A)))
            if ll > best_ll:
                best_ll, best_rho, best_beta = ll, rho, beta
        except np.linalg.LinAlgError:
            continue
    return {"rho": best_rho, "beta": best_beta, "ll": best_ll}


def lesage_pace_effects(beta_AI, theta_AI, rho, W):
    """Decompose AI policy effect into direct / indirect / total."""
    n = W.shape[0]
    A_inv = inv(np.eye(n) - rho * W)
    M = A_inv @ (beta_AI * np.eye(n) + theta_AI * W)
    direct   = np.mean(np.diag(M))
    total    = M.mean()
    indirect = total - direct
    return {"direct": direct, "indirect": indirect, "total": total}


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
def main():
    # Province × year panel (already aggregated)
    df = pd.read_parquet(DATA_DIR / "province_panel.parquet")
    province_meta = pd.read_parquet(DATA_DIR / "province_meta.parquet")
    centroids = province_meta[["lat", "lon"]].values
    gdp_avg   = province_meta["gdp_2018"].values

    # Build three weight matrices
    Ws = {
        "W_dist": W_inverse_distance(centroids),
        "W_econ": W_economic(gdp_avg),
        # W_adj would require an adjacency list — omitted in this skeleton
    }

    rows = []
    for years_yr in df["year"].unique():
        sub = df[df["year"] == years_yr].sort_values("province_id").reset_index(drop=True)
        y  = sub["GW"].values
        AI = sub["AI"].values
        ctrl_cols = ["Size_avg", "GDP", "Industry_share"]
        Xc = sub[ctrl_cols].values
        for w_name, W in Ws.items():
            X = np.column_stack([np.ones(len(sub)), AI, Xc])
            WX = W @ np.column_stack([AI, Xc])
            r = estimate_sdm(y, X, WX, W)
            beta_AI  = r["beta"][1]
            theta_AI = r["beta"][1 + X.shape[1]]   # first WX coef is for AI
            eff = lesage_pace_effects(beta_AI, theta_AI, r["rho"], W)
            rows.append({"year": years_yr, "W": w_name, "rho": r["rho"],
                         "direct": eff["direct"], "indirect": eff["indirect"],
                         "total": eff["total"]})

    out = pd.DataFrame(rows)
    out.to_csv(RESULTS_DIR / "spatial_durbin.csv", index=False)
    print(out.groupby("W")[["direct", "indirect", "total"]].mean())


if __name__ == "__main__":
    main()
