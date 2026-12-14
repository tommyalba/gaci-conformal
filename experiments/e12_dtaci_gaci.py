"""E12: per-group DtACI baseline (methodology review G3).

GACI uses constant gamma=0.01 per group; grade G sees only ~566 stream
arrivals and its score window never fills. Does a decaying step size
(DtACI, gamma_t = gamma0/sqrt(t+1)) change the grade-G result?

Same pipeline as E4/E9 (prep from e9_unseen_groups), grade grouping,
per-group ACI with dtaci=True. Reports marginal + worst-group coverage
and per-group stats vs the constant-gamma GACI reference (e4_metrics).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "src"))
from aci import ACI  # noqa: E402
from e4_group_aci import ALPHA, GAMMA, WINDOW, MIN_GROUP, group_stats  # noqa: E402
from e9_unseen_groups import prep  # noqa: E402

OUT = ROOT / "results"


def run_gaci_dtaci(pred_cal, y_cal, groups_cal, pred_stream, y_stream,
                   groups_stream):
    """run_gaci with dtaci=True per group (constant-gamma reference: e4)."""
    uniq = sorted(set(groups_stream))
    acis = {}
    for g in uniq:
        aci = ACI(alpha=ALPHA, gamma=GAMMA, window=WINDOW, dtaci=True)
        m = groups_cal == g
        if m.sum() >= MIN_GROUP:
            aci.seed(y_cal[m], pred_cal[m])
        acis[g] = aci
    results = []
    for p, y, g in zip(pred_stream, y_stream, groups_stream):
        r = acis[g].step(float(p), float(y))
        results.append({**r, "group": g})
    return results


def main():
    y_cal, y_st, p_cal, p_st, g_cal, g_st = prep()
    res = run_gaci_dtaci(p_cal, y_cal, g_cal, p_st, y_st, g_st)
    cov = np.array([r["covered"] for r in res])
    wid = np.array([r["hi"] - r["lo"] for r in res])
    stats = group_stats(res, g_st)
    out = {
        "experiment": "E12_gaci_dtaci",
        "variant": "per-group ACI with dtaci=True (decaying step size)",
        "alpha": ALPHA, "gamma0": GAMMA, "window": WINDOW,
        "marginal_coverage": float(cov.mean()),
        "mean_width": float(wid.mean()),
        "worst_group_coverage": min(v["coverage"] for v in stats.values()),
        "per_group": stats,
    }
    (OUT / "e12_metrics.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2)[:3000])


if __name__ == "__main__":
    main()
