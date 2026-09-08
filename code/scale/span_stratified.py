"""Span-stratified re-analysis of the C4 scale-up (replaces the MOVE_SPAN=20 binary split).

Question (RESUME_2026-08-08 NEXT TASK 1): is "only 15 movers" a data limit or a threshold
artefact? All 156 windows carry a measured true az-span; the moving/static label is one
hardcoded cut at 20 deg. This script asks whether a *continuous* span analysis is viable and
what it says.

Three things are measured, all cluster-robust over the 67 (clip,source) sources:
  A. the span distribution itself (is it bimodal / atom-at-zero?)
  B. AzMAE vs true span -- does placement error depend on how much the source moves?
  C. estimated span vs true span -- a scale-free replacement for span_comp, which divides by
     the true span and therefore explodes for near-static windows.
"""
from __future__ import annotations
import json
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
# Resolve the sibling spikes relative to this file. `aggregate_c4.py` hardcodes
# <ROOT>/mmhoa/icassp2027, which is a *different worktree* on a different branch; that breaks
# as soon as this lane is checked out elsewhere. Keep the absolute path only as a fallback, and let
# ICASSP_SPIKE_ROOT override both.
_SPIKES = os.environ.get("ICASSP_SPIKE_ROOT") or os.path.dirname(HERE)
if not os.path.isdir(os.path.join(_SPIKES, "V1b_phase2", "results")):
    _SPIKES = "<ROOT>/mmhoa/icassp2027/spike_week12"
P2 = os.path.join(_SPIKES, "V1b_phase2")
V1C = os.path.join(_SPIKES, "V1c_omniaudio")
RNG = np.random.default_rng(12345)
B = 10000


def load_seg(dirp):
    out = {}
    rd = os.path.join(dirp, "results")
    for fn in os.listdir(rd):
        if fn.startswith("seg_") and fn.endswith(".json"):
            r = json.load(open(os.path.join(rd, fn)))
            out[r["tag"]] = r
    return out


def cluster_boot(fn, rows, B=B, alpha=0.05):
    """Bootstrap a statistic fn(list_of_rows) by resampling sources with replacement."""
    clusters = {}
    for r in rows:
        clusters.setdefault(r["source_id"], []).append(r)
    keys = list(clusters)
    point = fn(rows)
    if point is None:
        return None
    vals = []
    for _ in range(B):
        pick = RNG.integers(0, len(keys), size=len(keys))
        pool = [r for i in pick for r in clusters[keys[i]]]
        v = fn(pool)
        if v is not None and np.isfinite(v):
            vals.append(v)
    vals = np.array(vals)
    return dict(point=round(float(point), 3),
                lo=round(float(np.percentile(vals, 100 * alpha / 2)), 3),
                hi=round(float(np.percentile(vals, 100 * (1 - alpha / 2))), 3),
                n_win=len(rows), n_clust=len(keys))


def slope_through_origin(rows, xk, yk):
    """Least-squares slope of y = k*x (no intercept): the span-expansion factor.
    Well defined even when many x are 0, unlike the per-window ratio y/x."""
    x = np.array([r[xk] for r in rows], float)
    y = np.array([r[yk] for r in rows], float)
    d = float((x * x).sum())
    return float((x * y).sum() / d) if d > 0 else None


def pearson(rows, xk, yk):
    x = np.array([r[xk] for r in rows], float)
    y = np.array([r[yk] for r in rows], float)
    if len(x) < 3 or x.std() == 0 or y.std() == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def mean_of(rows, k):
    v = [r[k] for r in rows if r.get(k) is not None and np.isfinite(r[k])]
    return float(np.mean(v)) if v else None


def main():
    windows = json.load(open(os.path.join(HERE, "results", "selected_windows_c4.json")))
    visage = load_seg(P2)
    omni = load_seg(V1C)

    rows = []
    for w in windows:
        tag = f"{w['clip']}_{w['win_f'][0]}"
        vg, om = visage.get(tag), omni.get(tag)
        r = dict(tag=tag, source_id=w.get("source_id", w["clip"]), room=w.get("room"),
                 cls=w["class_names"][0], gt_span=float(w["win_az_span"]),
                 kind=w["kind"])
        if vg:
            s = vg["scores"]["raw_visage_sam2"]
            r["visage_raw"] = s["azmae_hi"]
            r["visage_est_span"] = s["est_span"]
        if om:
            s = om["scores"]["raw_best"]
            r["omni_raw"] = s["azmae_hi"]
            r["omni_est_span"] = s["est_span"]
        rows.append(r)

    have = [r for r in rows if "visage_raw" in r and "omni_raw" in r]
    span = np.array([r["gt_span"] for r in have])

    out = {}

    # --- A. distribution -------------------------------------------------
    out["distribution"] = dict(
        n=len(have), n_sources=len({r["source_id"] for r in have}),
        exact_zero=int((span == 0).sum()),
        gt0_lt20=int(((span > 0) & (span < 20)).sum()),
        ge20=int((span >= 20).sum()),
        percentiles={str(p): round(float(np.percentile(span, p)), 1)
                     for p in (0, 10, 25, 50, 60, 70, 75, 80, 90, 95, 100)},
        nonzero_percentiles={str(p): round(float(np.percentile(span[span > 0], p)), 1)
                             for p in (0, 10, 25, 50, 75, 90, 100)},
        # a gap test: is there empty space between the zero atom and the >=20 group?
        nonzero_sorted_first20=[round(float(v), 1) for v in np.sort(span[span > 0])[:20]],
        max_gap_in_nonzero=round(float(np.diff(np.sort(span[span > 0])).max()), 1),
    )

    # --- B. AzMAE vs span ------------------------------------------------
    bins = [(0, 0.001, "span=0"), (0.001, 5, "0<s<5"), (5, 20, "5<=s<20"),
            (20, 45, "20<=s<45"), (45, 1e9, "s>=45")]
    out["azmae_by_span_bin"] = {}
    for lo, hi, lab in bins:
        sub = [r for r in have if lo <= r["gt_span"] < hi]
        if not sub:
            continue
        out["azmae_by_span_bin"][lab] = dict(
            n=len(sub), n_src=len({r["source_id"] for r in sub}),
            visage=cluster_boot(lambda rr: mean_of(rr, "visage_raw"), sub),
            omni=cluster_boot(lambda rr: mean_of(rr, "omni_raw"), sub))

    out["azmae_vs_span_corr"] = {
        m: cluster_boot(lambda rr, m=m: pearson(rr, "gt_span", m), have)
        for m in ("visage_raw", "omni_raw")}

    # --- C. est_span vs gt_span (scale-free span fidelity) ---------------
    nz = [r for r in have if r["gt_span"] > 0]
    out["span_expansion_slope"] = {
        "all156": {m: cluster_boot(lambda rr, m=m: slope_through_origin(rr, "gt_span", m), have)
                   for m in ("visage_est_span", "omni_est_span")},
        "nonzero_only": {m: cluster_boot(lambda rr, m=m: slope_through_origin(rr, "gt_span", m), nz)
                         for m in ("visage_est_span", "omni_est_span")},
    }
    out["est_span_at_zero_gt"] = {
        m: cluster_boot(lambda rr, m=m: mean_of(rr, m), [r for r in have if r["gt_span"] == 0])
        for m in ("visage_est_span", "omni_est_span")}
    out["est_span_corr_with_gt"] = {
        m: cluster_boot(lambda rr, m=m: pearson(rr, "gt_span", m), have)
        for m in ("visage_est_span", "omni_est_span")}

    # honesty check: least-squares-through-origin weights each window by x^2, so a slope fitted
    # over 63 nonzero windows can still be carried almost entirely by the 15 big movers.
    sp = np.array([r["gt_span"] for r in have], float)
    lev = sp ** 2 / (sp ** 2).sum()
    out["slope_leverage_share"] = dict(
        ge20=round(float(lev[sp >= 20].sum()), 3),
        gt0_lt20=round(float(lev[(sp > 0) & (sp < 20)].sum()), 3))
    out["median_ratio_by_floor"] = {
        f"span>={f}": {m: round(float(np.median([r[f"{m}_est_span"] / r["gt_span"]
                                                 for r in have if r["gt_span"] >= f])), 2)
                       for m in ("visage", "omni")}
        for f in (1, 5, 20)}

    # legacy ratio metric, for the record: how badly it blows up near zero
    for r in have:
        for m in ("visage", "omni"):
            r[f"{m}_ratio"] = r[f"{m}_est_span"] / max(r["gt_span"], 1e-6)
    out["legacy_span_comp_ratio"] = {
        lab: {m: round(float(np.median([r[f"{m}_ratio"] for r in have if lo <= r["gt_span"] < hi])), 2)
              for m in ("visage", "omni")}
        for lo, hi, lab in bins if any(lo <= r["gt_span"] < hi for r in have)}

    op = os.path.join(HERE, "results", "span_stratified.json")
    json.dump(out, open(op, "w"), indent=1)
    print(json.dumps(out, indent=1))
    print("\nwrote", op)


if __name__ == "__main__":
    main()
