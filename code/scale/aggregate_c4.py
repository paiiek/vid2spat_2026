"""C4 scale-up aggregation with confidence intervals + cluster-robust stats.

Loads per-window ViSAGe (V1b_phase2/results) and OmniAudio (V1c_omniaudio/results) seg JSONs,
joins them to the C4 window list (for source_id/room/class cluster tags), and produces the
benchmark-grade aggregate the spike lacked:

  * per-window mean + 95% percentile-bootstrap CI (B=10000)     -- the naive n
  * CLUSTER bootstrap over the 11 (clip,source) sources          -- honest CI given nesting
  * per-source mean-of-means ("independent-n"=#sources) + CI     -- the conservative headline
  * n=12 (seed) vs n=all comparison for every headline number
  * master_table_scaled.json + results_table_scaled.tex fragment

Metrics (all energy-weighted / high-energy, identical scoring.py as the spike):
  raw:  ViSAGe raw_visage_sam2.azmae_hi ; OmniAudio raw_best.azmae_hi
  pred: resteer_pred.azmae_hi (+ r) ; orac: resteer_oracle.azmae_hi (+ r)
"""
from __future__ import annotations
import json
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
P2 = "<ROOT>/mmhoa/icassp2027/spike_week12/V1b_phase2"
V1C = "<ROOT>/mmhoa/icassp2027/spike_week12/V1c_omniaudio"
WINDOWS = os.path.join(HERE, "results", "selected_windows_c4.json")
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


def boot_ci(vals, stat=np.mean, B=B, alpha=0.05):
    a = np.asarray([v for v in vals if v is not None and np.isfinite(v)], float)
    if len(a) == 0:
        return dict(mean=None, lo=None, hi=None, n=0, std=None)
    if len(a) == 1:
        m = float(a[0]); return dict(mean=m, lo=m, hi=m, n=1, std=0.0)
    idx = RNG.integers(0, len(a), size=(B, len(a)))
    bs = stat(a[idx], axis=1)
    return dict(mean=round(float(a.mean()), 2), lo=round(float(np.percentile(bs, 100*alpha/2)), 2),
                hi=round(float(np.percentile(bs, 100*(1-alpha/2))), 2),
                median=round(float(np.median(a)), 2), std=round(float(a.std(ddof=1)), 2), n=int(len(a)))


def cluster_boot_ci(vals, clusters, B=B, alpha=0.05):
    """Cluster bootstrap: resample sources (clusters) with replacement, pool their windows,
    take the grand mean. CI widens to reflect within-source correlation."""
    pairs = [(v, c) for v, c in zip(vals, clusters) if v is not None and np.isfinite(v)]
    if not pairs:
        return dict(mean=None, lo=None, hi=None, n_win=0, n_clust=0)
    v = np.array([p[0] for p in pairs], float)
    c = np.array([p[1] for p in pairs])
    uc = np.unique(c)
    by = {u: v[c == u] for u in uc}
    means = []
    for _ in range(B):
        pick = RNG.integers(0, len(uc), size=len(uc))
        pool = np.concatenate([by[uc[i]] for i in pick])
        means.append(pool.mean())
    means = np.array(means)
    return dict(mean=round(float(v.mean()), 2),
                lo=round(float(np.percentile(means, 100*alpha/2)), 2),
                hi=round(float(np.percentile(means, 100*(1-alpha/2))), 2),
                n_win=int(len(v)), n_clust=int(len(uc)))


def per_source_mean_ci(vals, clusters, B=B, alpha=0.05):
    """Each source -> its window-mean; report mean over the source-means + bootstrap over sources."""
    pairs = [(v, c) for v, c in zip(vals, clusters) if v is not None and np.isfinite(v)]
    if not pairs:
        return dict(mean=None, lo=None, hi=None, n_clust=0)
    v = np.array([p[0] for p in pairs], float)
    c = np.array([p[1] for p in pairs])
    uc = np.unique(c)
    smeans = np.array([v[c == u].mean() for u in uc])
    if len(smeans) == 1:
        m = float(smeans[0]); return dict(mean=m, lo=m, hi=m, n_clust=1, source_means={uc[0]: round(m,1)})
    idx = RNG.integers(0, len(smeans), size=(B, len(smeans)))
    bs = smeans[idx].mean(axis=1)
    return dict(mean=round(float(smeans.mean()), 2),
                lo=round(float(np.percentile(bs, 100*alpha/2)), 2),
                hi=round(float(np.percentile(bs, 100*(1-alpha/2))), 2),
                median=round(float(np.median(smeans)), 2),
                n_clust=int(len(uc)),
                source_means={str(u): round(float(v[c == u].mean()), 1) for u in uc})


def collect(windows, visage, omni):
    rows = []
    for w in windows:
        tag = f"{w['clip']}_{w['win_f'][0]}"
        vg = visage.get(tag); om = omni.get(tag)
        row = dict(tag=tag, kind=w["kind"], source_id=w.get("source_id", w["clip"]),
                   room=w.get("room"), cls=w["class_names"][0], gt_span=w["win_az_span"],
                   in_seed12=w.get("in_seed12", False),
                   has_visage=vg is not None, has_omni=om is not None)
        if vg:
            s = vg["scores"]
            row["visage_raw"] = s["raw_visage_sam2"]["azmae_hi"]
            row["visage_raw_mocapcond"] = s.get("raw_visage_mocap", {}).get("azmae_hi")
            row["visage_raw_spancomp"] = s["raw_visage_sam2"]["span_comp"]
            row["visage_pred"] = s["resteer_pred"]["azmae_hi"]; row["visage_pred_r"] = s["resteer_pred"]["r"]
            row["visage_orac"] = s["resteer_oracle"]["azmae_hi"]; row["visage_orac_r"] = s["resteer_oracle"]["r"]
        if om:
            s = om["scores"]
            row["omni_raw"] = s["raw_best"]["azmae_hi"]; row["omni_best_hyp"] = om.get("best_hyp")
            row["omni_raw_wxyz"] = s["raw_wxyz"]["azmae_hi"]; row["omni_raw_acn"] = s["raw_acn"]["azmae_hi"]
            row["omni_raw_spancomp"] = s["raw_best"]["span_comp"]
            row["omni_pred"] = s["resteer_pred"]["azmae_hi"]; row["omni_pred_r"] = s["resteer_pred"]["r"]
            row["omni_orac"] = s["resteer_oracle"]["azmae_hi"]; row["omni_orac_r"] = s["resteer_oracle"]["r"]
        rows.append(row)
    return rows


def summarise(rows, field, kind=None, seed12_only=False):
    sub = [r for r in rows if (kind is None or r["kind"] == kind)
           and (not seed12_only or r["in_seed12"]) and field in r and r[field] is not None]
    vals = [r[field] for r in sub]
    clusters = [r["source_id"] for r in sub]
    return dict(
        per_window=boot_ci(vals),
        cluster=cluster_boot_ci(vals, clusters),
        per_source=per_source_mean_ci(vals, clusters),
    )


FIELDS = ["visage_raw", "visage_pred", "visage_orac",
          "omni_raw", "omni_pred", "omni_orac"]


def main():
    windows = json.load(open(WINDOWS))
    visage = load_seg(P2)
    omni = load_seg(V1C)
    rows = collect(windows, visage, omni)
    json.dump(rows, open(os.path.join(HERE, "results", "per_window_c4.json"), "w"), indent=1)

    out = {"n_windows_total": len(rows),
           "n_visage_done": sum(r["has_visage"] for r in rows),
           "n_omni_done": sum(r["has_omni"] for r in rows),
           "n_moving": sum(r["kind"] == "moving" for r in rows),
           "n_static": sum(r["kind"] == "static" for r in rows),
           "n_sources": len({r["source_id"] for r in rows}),
           "n_rooms": len({r["room"] for r in rows}),
           "large": {}, "seed12": {}}
    for kind in ("moving", "static", None):
        kn = kind or "all"
        out["large"][kn] = {f: summarise(rows, f, kind) for f in FIELDS}
        out["seed12"][kn] = {f: summarise(rows, f, kind, seed12_only=True) for f in FIELDS}
    # span compression (movers) raw
    out["moving_raw_spancomp"] = {
        "visage": boot_ci([r["visage_raw_spancomp"] for r in rows if r["kind"] == "moving" and "visage_raw_spancomp" in r]),
        "omni": boot_ci([r["omni_raw_spancomp"] for r in rows if r["kind"] == "moving" and "omni_raw_spancomp" in r]),
    }
    json.dump(out, open(os.path.join(HERE, "results", "aggregate_c4.json"), "w"), indent=1)

    def fmt(d):
        pw, cl, ps = d["per_window"], d["cluster"], d["per_source"]
        return (f"win n={pw['n']:>2} {pw['mean']:>6}[{pw['lo']},{pw['hi']}] | "
                f"clust[{cl['lo']},{cl['hi']}] | src n={ps['n_clust']:>2} {ps['mean']:>6}[{ps['lo']},{ps['hi']}]")
    print(f"\n=== C4 aggregate: {out['n_visage_done']} visage / {out['n_omni_done']} omni done, "
          f"{out['n_moving']}mv+{out['n_static']}st, {out['n_sources']} sources / {out['n_rooms']} rooms ===")
    for kind in ("moving", "static"):
        print(f"\n-- {kind.upper()} --  (AzMAE deg; [95% CI])")
        for f in FIELDS:
            L = out["large"][kind][f]; S = out["seed12"][kind][f]
            print(f"  {f:12s} LARGE {fmt(L)}")
            print(f"  {'':12s} seed12 win {S['per_window']['mean']} [{S['per_window']['lo']},{S['per_window']['hi']}] (n={S['per_window']['n']})")


if __name__ == "__main__":
    main()
