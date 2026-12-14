# tests/test_stage5_6_causal.py
from pathlib import Path
import numpy as np
import pandas as pd
from src.causal.ope_estimators import compute_ope_point_estimates
from src.causal.cuped_ab_sim import compute_mde, cuped_adjust


def test_synthetic_unbiasedness() -> None:
    rng = np.random.default_rng(123)
    n = 40_000
    p0 = rng.uniform(0.2, 0.8, size=n)
    pi_e = 1.0 - p0
    # True reward depends on covariate x; true value under pi_e is known analytically
    x = rng.normal(0.0, 1.0, size=n)
    mu_true = 1.0 / (1.0 + np.exp(-x))
    r_obs = (rng.random(n) < mu_true).astype(np.float64)
    r_hat = mu_true + rng.normal(0.0, 0.05, size=n)

    est = compute_ope_point_estimates(r_obs, r_hat, p0, pi_e, clip_max=20.0)
    true_val = float(np.sum(pi_e * mu_true) / np.sum(pi_e))
    assert (
        abs(est["Doubly_Robust"] - true_val) < 0.02
    ), f"DR bias too high: {est['Doubly_Robust']} vs {true_val}"

    # Verify CUPED variance reduction preserves mean and lowers variance
    y = 0.5 * x + rng.normal(0.0, 1.0, size=n)
    y_adj, _, rho = cuped_adjust(y, x)
    assert abs(np.mean(y_adj) - np.mean(y)) < 1e-6
    assert np.var(y_adj) < np.var(y) * 0.85
    assert compute_mde(0.15, 5000, rho=rho) < compute_mde(0.15, 5000, rho=0.0)


def verify_all_causal_outputs() -> None:
    test_synthetic_unbiasedness()
    res_dir = Path("artifacts/results")
    for fname in [
        "stage4_holdout_metrics.csv",
        "stage5_ope_results.csv",
        "stage6_cuped_ab_readout.csv",
        "stage6_pareto_frontier.csv",
        "stage7_slice_breakdown.csv",
        "stage7_error_audit.csv",
    ]:
        assert (res_dir / fname).is_file(), f"Missing output artifact: {fname}"

    print("ALL STAGE 5, 6 & 7 CAUSAL AND DIAGNOSTIC CHECKS PASSED SUCCESSFULLY!")


if __name__ == "__main__":
    verify_all_causal_outputs()
