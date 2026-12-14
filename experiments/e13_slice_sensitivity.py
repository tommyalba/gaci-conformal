"""E13: slice-sensitivity check (methodology review G2).

Every reported number conditions on ONE deterministic 200k-row slice
(np.linspace thin of the cleaned Lending Club tape). This reruns the E4
grade-grouping pipeline on an alternative slice: a seeded random thin
(rng.choice without replacement, then chronological order preserved)
of the same cleaned rows, same 55/10/35 split, same ridge + conformal
machinery. Reports whether the headline numbers (ACI worst-group ~0.23,
GACI worst-group ~0.89) are stable to the slice realization.

Writes results/e13_metrics.json. Deterministic given SEED.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "src"))
from aci import ACI, SplitConformal  # noqa: E402
from e4_group_aci import (ALPHA, CAL_FRAC, CATEGORICAL, GAMMA, MAX_ROWS,  # noqa: E402
                          NUMERIC, TRAIN_FRAC, WINDOW, build_features,
                          group_stats, ridge_fit, run_gaci)

OUT = ROOT / "results"
RAW = Path.home() / "projects/credit_risk_modeling/data/raw/loan_data_2007_2014.csv"
SEED = 20261215


def prep_alt_slice(seed=SEED):
    """Same cleaning/sorting as e4/e9, but MAX_ROWS chosen by seeded
    random thin instead of np.linspace."""
    usecols = ["issue_d", "int_rate", "grade"] + NUMERIC + list(CATEGORICAL)
    df = pd.read_csv(RAW, usecols=lambda c: c in usecols, low_memory=False)
    df = df.dropna(subset=["issue_d", "int_rate", "grade"])
    df["issue_d"] = pd.to_datetime(df["issue_d"], format="%b-%y", errors="coerce")
    df = df.dropna(subset=["issue_d"]).sort_values("issue_d").reset_index(drop=True)
    if len(df) > MAX_ROWS:
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(len(df), size=MAX_ROWS, replace=False))
        df = df.iloc[idx].reset_index(drop=True)
    df["grade"] = df["grade"].astype(str).str.strip().str[0].str.upper()
    df = df[df["grade"].isin(list("ABCDEFG"))].reset_index(drop=True)
    y = pd.to_numeric(df["int_rate"], errors="coerce").to_numpy() / 100.0
    mask = ~np.isnan(y)
    df, y = df.loc[mask].reset_index(drop=True), y[mask]
    groups = df["grade"].to_numpy()
    n = len(y)
    n_train = int(n * TRAIN_FRAC)
    X, _ = build_features(df, fit_rows=n_train)
    n_cal = int(n * CAL_FRAC)
    w = ridge_fit(X[:n_train], y[:n_train])
    return (y, X, w, n, n_train, n_cal, groups)


def main():
    y, X, w, n, n_train, n_cal, groups_all = prep_alt_slice()
    pred_cal = X[n_train:n_train + n_cal] @ w
    pred_stream = X[n_train + n_cal:] @ w
    y_cal, y_stream = y[n_train:n_train + n_cal], y[n_train + n_cal:]
    g_cal, g_stream = groups_all[n_train:n_train + n_cal], groups_all[n_train + n_cal:]
    print(f"alt slice: n={n} train={n_train} cal={n_cal} "
          f"stream={n - n_train - n_cal} seed={SEED}", flush=True)

    aci = ACI(alpha=ALPHA, gamma=GAMMA, window=WINDOW).seed(y_cal, pred_cal)
    a_res = aci.run(pred_stream, y_stream)
    cov_a = np.array([r["covered"] for r in a_res])
    w_a = np.array([r["hi"] - r["lo"] for r in a_res])

    g_res = run_gaci(pred_cal, y_cal, g_cal, pred_stream, y_stream, g_stream,
                     pooled=False)
    cov_g = np.array([r["covered"] for r in g_res])
    w_g = np.array([r["hi"] - r["lo"] for r in g_res])

    # marginal ACI per-group stats (aci.run rows lack 'group'; attach it)
    for r, g in zip(a_res, g_stream):
        r["group"] = g
    a_stats = group_stats(a_res, g_stream)
    g_stats = group_stats(g_res, g_stream)
    out = {
        "experiment": "E13_slice_sensitivity",
        "slice": f"seeded random thin MAX_ROWS={MAX_ROWS} seed={SEED} "
                 "(vs np.linspace in e4)",
        "n": int(n), "alpha": ALPHA, "gamma": GAMMA, "window": WINDOW,
        "aci": {"marginal_coverage": float(cov_a.mean()),
                "mean_width": float(w_a.mean()),
                "worst_group_coverage": min(v["coverage"] for v in a_stats.values()),
                "per_group": a_stats},
        "gaci": {"marginal_coverage": float(cov_g.mean()),
                 "mean_width": float(w_g.mean()),
                 "worst_group_coverage": min(v["coverage"] for v in g_stats.values()),
                 "per_group": g_stats},
        "reference_e4": {"aci_worst": 0.2297, "gaci_worst": 0.8922},
    }
    (OUT / "e13_metrics.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if k != "aci" and k != "gaci"},
                     indent=2))
    print("aci_worst=%.4f gaci_worst=%.4f" %
          (out["aci"]["worst_group_coverage"], out["gaci"]["worst_group_coverage"]))


if __name__ == "__main__":
    main()
