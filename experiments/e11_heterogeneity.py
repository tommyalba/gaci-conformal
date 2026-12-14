"""E11: does per-group difficulty heterogeneity predict the masking gap?

Motivated by methodology review G1: the paper claims GACI helps "exactly
when groups differ in conditional difficulty" but never measured
heterogeneity. This experiment quantifies it across all nine groupings
(E5 lending + E6 electricity) using only saved artifacts:

- heterogeneity proxy: coefficient of variation of per-group GACI mean
  width. GACI's per-group width is that group's own residual quantile,
  so width spread measures conditional-difficulty spread independent of
  coverage outcomes. Validated below against raw |y-pred| residual
  spread on the four groupings with per-step series (grade, hour_band,
  day_type, month).
- outcomes: ACI worst-group deficit (0.90 - worst), coverage spread
  (std/range of per-group ACI coverage -- captures redistribution, not
  just worst-group misses), and GACI gain.

Reads results/e5_metrics.json, e6_metrics.json, e4_series.npz,
e2_series.npz. Writes results/e11_heterogeneity.json. Deterministic.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
ALPHA_TARGET = 0.90


def spearman(x, y):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    rx -= rx.mean()
    ry -= ry.mean()
    return float((rx * ry).sum() / np.sqrt((rx**2).sum() * (ry**2).sum()))


def cv(vals):
    vals = np.asarray(vals, float)
    return float(vals.std() / vals.mean()) if len(vals) > 1 and vals.mean() else 0.0


def grouping_rows():
    e5 = json.load(open(RES / "e5_metrics.json"))
    e6 = json.load(open(RES / "e6_metrics.json"))
    rows = []
    for domain, groupings in [("lending", e5["groupings"]),
                              ("electricity", e6["groupings"])]:
        for name, gv in groupings.items():
            widths = [v["mean_width"] for v in gv["gaci"]["per_group"].values()]
            covs = list(gv["aci"]["per_group_coverage"].values())
            aci_w = gv["aci"]["worst_group_coverage"]
            gaci_w = gv["gaci"]["worst_group_coverage"]
            rows.append({
                "domain": domain, "grouping": name, "k_groups": gv["k_groups"],
                "het_cv_width": cv(widths),
                "aci_worst_group": aci_w,
                "gaci_worst_group": gaci_w,
                "worst_group_deficit": ALPHA_TARGET - aci_w,
                "gaci_gain": gaci_w - aci_w,
                "aci_coverage_sd": float(np.std(covs)),
                "aci_coverage_range": float(max(covs) - min(covs)),
            })
    return rows


def residual_spread_checks():
    """True |y-pred| q90 spread per group, where per-step series exist."""
    out = {}
    z4 = np.load(RES / "e4_series.npz", allow_pickle=True)
    g = z4["groups"]
    res = np.abs(z4["y"] - z4["pred"])
    qs = [np.quantile(res[g == gr], 0.9) for gr in "ABCDEFG"]
    out["lending/grade"] = {"resid_q90_cv": cv(qs),
                            "resid_q90_range": float(max(qs) - min(qs))}

    z2 = np.load(RES / "e2_series.npz", allow_pickle=True)
    dt = z2["dates"].astype("datetime64[m]")
    hour = ((dt.astype("datetime64[h]") - dt.astype("datetime64[D]"))
            / np.timedelta64(1, "h")).astype(int) % 24
    dow = ((dt.astype("datetime64[D]") - np.datetime64("1970-01-05", "D"))
           / np.timedelta64(1, "D")).astype(int) % 7
    month = ((dt.astype("datetime64[M]") - np.datetime64("1970-01", "M"))
             / np.timedelta64(1, "M")).astype(int) % 12 + 1
    res2 = np.abs(z2["y"] - z2["pred"])
    label_sets = {
        "electricity/hour_band": np.select(
            [hour < 6, hour < 12, hour < 18],
            ["night", "morning", "afternoon"], default="evening"),
        "electricity/day_type": np.where(dow < 5, "weekday", "weekend"),
        "electricity/month": month.astype(str),
    }
    for key, labels in label_sets.items():
        uniq = sorted(set(labels.tolist()))
        qs = [np.quantile(res2[labels == u], 0.9) for u in uniq]
        out[key] = {"resid_q90_cv": cv(qs),
                    "resid_q90_range": float(max(qs) - min(qs))}
    return out


def main():
    rows = grouping_rows()
    checks = residual_spread_checks()

    het = [r["het_cv_width"] for r in rows]
    correlations = {
        "all_groupings": {
            "het_vs_worst_deficit": spearman(het, [r["worst_group_deficit"] for r in rows]),
            "het_vs_gaci_gain": spearman(het, [r["gaci_gain"] for r in rows]),
            "het_vs_coverage_sd": spearman(het, [r["aci_coverage_sd"] for r in rows]),
        },
        "excl_k1_issue_year": {
            "het_vs_worst_deficit": spearman(
                [r["het_cv_width"] for r in rows if r["k_groups"] > 1],
                [r["worst_group_deficit"] for r in rows if r["k_groups"] > 1]),
            "het_vs_gaci_gain": spearman(
                [r["het_cv_width"] for r in rows if r["k_groups"] > 1],
                [r["gaci_gain"] for r in rows if r["k_groups"] > 1]),
        },
    }

    # proxy validation: GACI-width CV vs true residual q90 CV
    proxy = {}
    for r in rows:
        key = f"{r['domain']}/{r['grouping']}"
        if key in checks:
            proxy[key] = {
                "width_cv": r["het_cv_width"],
                "resid_q90_cv": checks[key]["resid_q90_cv"],
            }

    result = {"experiment": "E11_heterogeneity_gap",
              "target": ALPHA_TARGET,
              "groupings": rows,
              "spearman": correlations,
              "residual_spread_checks": checks,
              "proxy_validation": proxy}
    out = RES / "e11_heterogeneity.json"
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps({"wrote": str(out), "n_groupings": len(rows),
                      "spearman_all": correlations["all_groupings"],
                      "proxy": proxy}, indent=2))


if __name__ == "__main__":
    main()
