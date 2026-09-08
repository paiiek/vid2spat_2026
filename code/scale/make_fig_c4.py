"""C4 scaled benchmark figure: (A) grouped bars raw/pred/oracle x model with 95% CI whiskers,
(B) per-window raw AzMAE distribution by source (shows every window fails, colour = source),
(C) n=12 seed spike vs n=all scaled means side-by-side. Reads aggregate_c4.json + per_window_c4.json.
"""
from __future__ import annotations
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
agg = json.load(open(os.path.join(HERE, "results", "aggregate_c4.json")))
rows = json.load(open(os.path.join(HERE, "results", "per_window_c4.json")))


def band(kind, field):
    d = agg["large"][kind][field]["per_window"]
    return d["mean"], d["lo"], d["hi"]


fig = plt.figure(figsize=(14, 4.6))
gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.5, 1.0])

# ---- (A) grouped bars with CI ----
axA = fig.add_subplot(gs[0, 0])
variants = [("raw", "raw"), ("pred", "predicted re-steer"), ("orac", "oracle re-steer")]
models = [("visage", "ViSAGe", "#d1495b"), ("omni", "OmniAudio", "#e07a1f")]
x = np.arange(len(variants)); w = 0.36
for j, (mk, ml, mc) in enumerate(models):
    ms = []; los = []; his = []
    for vk, _ in variants:
        m, lo, hi = band("moving", f"{mk}_{vk}")
        ms.append(m); los.append(m - lo); his.append(hi - m)
    axA.bar(x + (j - 0.5) * w, ms, w, yerr=[los, his], capsize=3, color=mc, label=ml, alpha=0.9)
axA.axhspan(15, 20, color="grey", alpha=0.15, zorder=0)
axA.text(2.0, 17.5, "reverb floor", fontsize=6.5, ha="center", color="#555")
axA.set_xticks(x); axA.set_xticklabels([v[1] for v in variants], rotation=15, fontsize=8)
axA.set_ylabel("moving AzMAE (deg)"); axA.set_title(f"(A) moving, n={agg['n_moving']} win (95% CI)", fontsize=9)
axA.legend(fontsize=7); axA.grid(axis="y", alpha=0.3)

# ---- (B) per-window raw AzMAE by source ----
axB = fig.add_subplot(gs[0, 1])
srcs = sorted({r["source_id"] for r in rows})
cmap = plt.cm.tab20(np.linspace(0, 1, len(srcs)))
scolor = {s: cmap[i] for i, s in enumerate(srcs)}
for i, r in enumerate([r for r in rows if r.get("has_visage")]):
    pass
plotted = [r for r in rows if r.get("visage_raw") is not None or r.get("omni_raw") is not None]
xs = np.arange(len(plotted))
for i, r in enumerate(plotted):
    c = scolor[r["source_id"]]
    if r.get("visage_raw") is not None:
        axB.scatter(i, r["visage_raw"], marker="o", s=22, color=c, edgecolor="#333", linewidth=0.3)
    if r.get("omni_raw") is not None:
        axB.scatter(i, r["omni_raw"], marker="^", s=22, color=c, edgecolor="#333", linewidth=0.3)
axB.axhspan(15, 20, color="grey", alpha=0.15)
axB.set_ylabel("raw AzMAE (deg)")
axB.set_xlabel("window (colour = source; o=ViSAGe, ^=OmniAudio)")
axB.set_title(f"(B) every raw window fails ({agg['n_sources']} sources / {agg['n_rooms']} rooms)", fontsize=9)
axB.grid(axis="y", alpha=0.3); axB.set_ylim(0, 200)

# ---- (C) n=12 vs n=all ----
axC = fig.add_subplot(gs[0, 2])
labels = ["ViSAGe\nraw", "OmniAudio\nraw"]
fields = ["visage_raw", "omni_raw"]
seed12 = [agg["seed12"]["moving"][f]["per_window"]["mean"] for f in fields]
large = [agg["large"]["moving"][f]["per_window"]["mean"] for f in fields]
large_lo = [agg["large"]["moving"][f]["per_window"]["mean"] - agg["large"]["moving"][f]["per_window"]["lo"] for f in fields]
large_hi = [agg["large"]["moving"][f]["per_window"]["hi"] - agg["large"]["moving"][f]["per_window"]["mean"] for f in fields]
xx = np.arange(len(labels))
axC.bar(xx - 0.2, seed12, 0.4, color="#999", label="n=12 spike")
axC.bar(xx + 0.2, large, 0.4, yerr=[large_lo, large_hi], capsize=3, color="#2a6f97",
        label=f"n={agg['n_moving']} scaled")
axC.set_xticks(xx); axC.set_xticklabels(labels, fontsize=8)
axC.set_ylabel("moving raw AzMAE (deg)"); axC.set_title("(C) spike vs scaled", fontsize=9)
axC.legend(fontsize=7); axC.grid(axis="y", alpha=0.3)

fig.suptitle("C4 scale-up: raw V2SA generators fail to place the source at scale; geometric re-steer fixes it",
             fontsize=11, y=1.02)
fig.tight_layout()
out = os.path.join(HERE, "figs", "c4_scaled_benchmark.png")
fig.savefig(out, dpi=140, bbox_inches="tight")
print("wrote", out)
