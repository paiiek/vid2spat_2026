"""Null control for the ORACLE-ATTRIBUTION decomposition.

The oracle takes min |az_cand - az_mocap| over ~8-16 candidates per frame, so it is
optimistically biased even if no candidate is the true source: with N candidates spread over the
panorama, the minimum of N errors is small by construction. This script measures that bias.

Null: keep each frame's candidate azimuth SET exactly as detected, but pair it with a mocap
azimuth drawn from a different segment's frame (permutation over segments). Everything else --
the min operation, the per-segment median, the clustering -- is identical. If the real oracle is
not clearly below the null, the "geometry is accurate" reading is not supported.
"""
from __future__ import annotations
import json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
D = json.load(open(os.path.join(HERE, "equirect_decomposition.json")))
RNG = np.random.default_rng(0)
NPERM = 200


def circ(a, b):
    return (a - b + 180) % 360 - 180


def seg_oracle(cand, gts):
    return float(np.median([np.abs(circ(np.array(c), g)).min() for c, g in zip(cand, gts)]))


def analyse(rows, name, out):
    real = np.array([seg_oracle(r["cand_az"], r["gt_az"]) for r in rows])
    # sanity: must reproduce the stored oracle medians
    stored = np.array([r["azmae_oracle"] for r in rows])
    assert np.allclose(real, stored, atol=0.06), (real, stored)  # 0.1-deg rounding only
    pool_gt = [g for r in rows for g in r["gt_az"]]
    nulls_med, nulls_mean = [], []
    for _ in range(NPERM):
        vals = []
        for r in rows:
            g = RNG.choice(pool_gt, len(r["gt_az"]))          # GT from a random other frame
            vals.append(float(np.median([np.abs(circ(np.array(c), gg)).min()
                                         for c, gg in zip(r["cand_az"], g)])))
        nulls_med.append(np.median(vals)); nulls_mean.append(np.mean(vals))
    o = dict(n=len(rows),
             oracle_median=round(float(np.median(real)), 1),
             oracle_mean=round(float(real.mean()), 1),
             null_median=round(float(np.mean(nulls_med)), 1),
             null_median_ci=[round(float(x), 1) for x in np.percentile(nulls_med, [2.5, 97.5])],
             null_mean=round(float(np.mean(nulls_mean)), 1),
             null_mean_ci=[round(float(x), 1) for x in np.percentile(nulls_mean, [2.5, 97.5])],
             p_null_leq_oracle_median=round(
                 float(np.mean(np.array(nulls_med) <= np.median(real))), 4))
    out[name] = o
    print(f"{name:10s} oracle med={o['oracle_median']} mean={o['oracle_mean']} | "
          f"NULL med={o['null_median']} {o['null_median_ci']} mean={o['null_mean']} "
          f"{o['null_mean_ci']} | p={o['p_null_leq_oracle_median']}")


def main():
    ns, sp = D["rows_nonspeech"], D["rows_speech"]
    out = {"n_perm": NPERM,
           "null": "each frame's detected candidate set paired with a mocap azimuth sampled from "
                   "the same set's pooled frames (segment identity destroyed)"}
    analyse(ns, "nonspeech", out)
    analyse(sp, "speech", out)
    analyse(ns + sp, "pooled", out)
    json.dump(out, open(os.path.join(HERE, "oracle_null_control.json"), "w"), indent=2)
    print("wrote oracle_null_control.json")


if __name__ == "__main__":
    main()
