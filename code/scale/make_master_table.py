"""Emit the scaled master-table fragment (JSON + LaTeX) from aggregate_c4.json (+ multiseed_c4.json).

Upgrades paper/results_table.{json,tex} from the n=12 spike to the C4 scaled n, adding 95% CIs
(per-window and cluster-robust per-source) so the table is benchmark-grade. Writes into
C4_scaleup/results/ (results_table_scaled.json, results_table_scaled.tex) for the paper to adopt.
"""
from __future__ import annotations
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
AGG = os.path.join(HERE, "results", "aggregate_c4.json")
MS = os.path.join(HERE, "results", "multiseed_c4.json")


def g(agg, kind, field):
    d = agg["large"][kind][field]
    return d["per_window"], d["cluster"], d["per_source"]


def ci(d):
    return f"{d['mean']} [{d['lo']}, {d['hi']}]" if d.get("mean") is not None else "--"


def main():
    agg = json.load(open(AGG))
    ms = json.load(open(MS)) if os.path.exists(MS) else None
    n_mv = agg["n_moving"]; n_st = agg["n_static"]
    nsrc = agg["n_sources"]; nroom = agg["n_rooms"]

    def row(model, field_prefix):
        out = {}
        for variant, suf in (("raw", "raw"), ("predicted", "pred"), ("oracle", "orac")):
            r = {}
            for kind in ("moving", "static"):
                pw, cl, ps = g(agg, kind, f"{field_prefix}_{suf}")
                r[kind] = dict(per_window=pw, cluster=cl, per_source=ps)
            out[variant] = r
        return out

    js = {
        "_meta": {
            "title": "Scaled master results table -- vid2spatial ICASSP 2027 (C4)",
            "gt": "STARSS23 optical-mocap per-source DoA (tracker-independent)",
            "n": f"{n_mv} moving + {n_st} static windows across {nsrc} sources / {nroom} rooms "
                 f"/ 3 continuous classes (exhaustive over the video-available STARSS23 subset), "
                 f"5 s windows, seed 0 main table.",
            "n_caveat": f"The video-available STARSS23 subset yields {nsrc} distinct (clip,source) "
                        f"physical sources; the {n_mv + n_st} windows are multiple temporal windows of "
                        f"those {nsrc} sources, so windows are NESTED within sources. Report per-window "
                        "CI AND cluster-robust (per-source) CI; the per-source mean is the conservative "
                        "headline.",
            "metric": "native intensity-vector DoA, energy-weighted; high-energy AzMAE deg vs mocap.",
            "ci": f"95% percentile bootstrap (B=10000); cluster bootstrap resamples the {nsrc} sources.",
            "reverb_floor_deg": "~15-20 per-frame decoder noise floor on real FOA (V1b_starss23).",
            "sources": {"C4_aggregate": "spike_week12/C4_scaleup/results/aggregate_c4.json",
                        "C4_multiseed": "spike_week12/C4_scaleup/results/multiseed_c4.json",
                        "seed12_spike": "V1b_PHASE2_VERDICT.md + V1c_VERDICT.md"},
        },
        "n_moving": n_mv, "n_static": n_st, "n_sources": nsrc, "n_rooms": nroom,
        "ViSAGe": row("ViSAGe", "visage"),
        "OmniAudio": row("OmniAudio", "omni"),
        "moving_raw_spancomp": agg["moving_raw_spancomp"],
        "seed12_comparison": {
            f: {kind: agg["seed12"][kind][f]["per_window"] for kind in ("moving", "static")}
            for f in ("visage_raw", "omni_raw", "visage_pred", "omni_pred", "visage_orac", "omni_orac")
        },
    }
    if ms:
        js["multiseed"] = ms["aggregate"]
    json.dump(js, open(os.path.join(HERE, "results", "results_table_scaled.json"), "w"), indent=1)

    # ---- LaTeX ----
    def cell(model_key, variant, kind, src=False):
        d = js[model_key][variant][kind]
        pick = d["per_source"] if src else d["per_window"]
        if pick.get("mean") is None:
            return "--"
        return f"{pick['mean']} [{pick['lo']},{pick['hi']}]"

    def msrow(model):
        if not ms:
            return "---", "---"
        mv = ms["aggregate"][model]["moving"]; st = ms["aggregate"][model]["static"]
        smv = f"{mv['win_mean']}$\\pm${mv['win_std']}" if mv["win_std"] is not None else str(mv["win_mean"])
        sst = f"{st['win_mean']}$\\pm${st['win_std']}" if st["win_std"] is not None else str(st["win_mean"])
        return smv, sst

    vg_ms_mv, vg_ms_st = msrow("visage")
    om_ms_mv, om_ms_st = msrow("omni")
    nseed = len(ms["seeds"]) if ms else 0

    tex = rf"""% SCALED master results table --- vid2spatial ICASSP 2027 (C4 scale-up)
% Numbers trace to: C4_scaleup/results/aggregate_c4.json, multiseed_c4.json.
% GT = STARSS23 optical-mocap per-source DoA (tracker-independent).
% n = {n_mv} moving + {n_st} static windows across {nsrc} sources / {nroom} rooms (exhaustive over the
%     video-available STARSS23 subset). Windows NESTED within {nsrc} sources -> both per-window and
%     cluster-robust (per-source) 95% bootstrap CIs are reported. seed 0 main table.
\begin{{table*}}[t]
\centering
\caption{{Trajectory fidelity on STARSS23 optical-mocap DoA (energy-weighted, native intensity-vector),
scaled to {n_mv}+{n_st} windows across {nsrc} sources/{nroom} rooms. Two recent video-to-spatial-audio
generators fail to place the source (raw AzMAE far above the $\sim$15--20$^\circ$ reverb floor); a
training-free geometric re-steer of the generator's \emph{{own}} omni content along the true trajectory
is near-perfect (oracle) and the deployable predicted variant recovers gross placement. Brackets are
95\% bootstrap CIs. Because the {nsrc} sources each contribute several windows, we give both the
per-window CI and the cluster-robust per-source mean.}}
\label{{tab:main_scaled}}
\small
\begin{{tabular}}{{llcccc}}
\toprule
Model & Variant & \multicolumn{{2}}{{c}}{{AzMAE $\downarrow$ per-window (mean [95\% CI] $^\circ$)}}
      & \multicolumn{{2}}{{c}}{{AzMAE per-source (mean [95\% CI] $^\circ$)}} \\
\cmidrule(lr){{3-4}}\cmidrule(lr){{5-6}}
 & & moving & static & moving & static \\
\midrule
\multirow{{3}}{{*}}{{\shortstack[l]{{ViSAGe\\ \scriptsize AR-DAC, FoV-crop}}}}
 & raw                & {cell('ViSAGe','raw','moving')} & {cell('ViSAGe','raw','static')} & {cell('ViSAGe','raw','moving',True)} & {cell('ViSAGe','raw','static',True)} \\
 & predicted re-steer & {cell('ViSAGe','predicted','moving')} & {cell('ViSAGe','predicted','static')} & {cell('ViSAGe','predicted','moving',True)} & {cell('ViSAGe','predicted','static',True)} \\
 & oracle re-steer    & \textbf{{{cell('ViSAGe','oracle','moving')}}} & \textbf{{{cell('ViSAGe','oracle','static')}}} & \textbf{{{cell('ViSAGe','oracle','moving',True)}}} & \textbf{{{cell('ViSAGe','oracle','static',True)}}} \\
\midrule
\multirow{{3}}{{*}}{{\shortstack[l]{{OmniAudio\\ \scriptsize diffusion, native 360}}}}
 & raw$^{{\S}}$       & {cell('OmniAudio','raw','moving')} & {cell('OmniAudio','raw','static')} & {cell('OmniAudio','raw','moving',True)} & {cell('OmniAudio','raw','static',True)} \\
 & predicted re-steer & {cell('OmniAudio','predicted','moving')} & {cell('OmniAudio','predicted','static')} & {cell('OmniAudio','predicted','moving',True)} & {cell('OmniAudio','predicted','static',True)} \\
 & oracle re-steer    & \textbf{{{cell('OmniAudio','oracle','moving')}}} & \textbf{{{cell('OmniAudio','oracle','static')}}} & \textbf{{{cell('OmniAudio','oracle','moving',True)}}} & \textbf{{{cell('OmniAudio','oracle','static',True)}}} \\
\bottomrule
\end{{tabular}}
\vspace{{2pt}}
\begin{{flushleft}}\scriptsize
Multi-seed raw AzMAE ({nseed} seeds, subset): ViSAGe moving {vg_ms_mv}, static {vg_ms_st};
OmniAudio moving {om_ms_mv}, static {om_ms_st} --- every run stays catastrophic.
$^{{\S}}$ OmniAudio raw = per-window best of two channel orderings (charitable). Raw span-compression
(moving) ViSAGe {js['moving_raw_spancomp']['visage']['mean']}$\times$, OmniAudio
{js['moving_raw_spancomp']['omni']['mean']}$\times$ (over-spin). Windows nested within {nsrc} sources.
\end{{flushleft}}
\end{{table*}}
"""
    open(os.path.join(HERE, "results", "results_table_scaled.tex"), "w").write(tex)
    print("wrote results_table_scaled.json + .tex")
    print(f"n={n_mv}mv+{n_st}st / {nsrc} sources / {nroom} rooms")
    for m in ("ViSAGe", "OmniAudio"):
        for v in ("raw", "predicted", "oracle"):
            print(f"  {m:10s} {v:10s} moving per-win {cell(m,v,'moving')}  per-src {cell(m,v,'moving',True)}"
                  f" | static per-win {cell(m,v,'static')}")


if __name__ == "__main__":
    main()
