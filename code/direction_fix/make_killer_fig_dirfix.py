"""Killer figure for the ICASSP 2027 vid2spatial paper.

One-glance thesis: video->spatial-audio GENERATORS do not place the source
(raw ViSAGe / raw OmniAudio over-spin incoherently), while a training-free
GEOMETRIC RE-STEER of the generator's own omni content tracks the true
mocap trajectory.

All traces are DECODED with the SAME native intensity-vector DoA decoder used
throughout the spike (foa_doa / scoring.doa_with_energy). GT is STARSS23
optical-mocap azimuth. NO numbers are invented: every line is a real decode of
a real FOA file on disk, GT is the real metadata.

Exemplar segment: fold4_room24_mix012_445 (domestic / vacuum, moving).
Chosen because the verdict (V1b_PHASE2_VERDICT.md sec 7) names it as the
clearest contrast: GT sweeps -120 -> -66 deg (54 deg end-to-end; robust
circular span 48 deg); raw ViSAGe over-spins to robust span 168 deg (3.5x), raw
OmniAudio to 191 deg (4.0x), predicted geometric re-steer tracks GT (r=0.99,
AzMAE 8 deg).

Span has TWO definitions and they must not be mixed: (A) raw min-max of the
series (GT 57, ViSAGe 273.5, OmniAudio 561.4 -- the estimates unwrapped, so this
accumulates on a spinning DoA and is not the paper's metric); (B) robust
circular span `circ_span_deg` (5-95th pct about the circular mean; GT 48,
ViSAGe 168, OmniAudio 191) -- this IS the span / span-compression metric of the
verdict tables and of the paper. Both are dumped to fig_killer_data.json.
"""
from __future__ import annotations
import os
import sys
import json
import numpy as np
import soundfile as sf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
SPIKE = "<ROOT>/mmhoa/icassp2027/spike_week12"
V1B = os.path.join(SPIKE, "V1b_phase2_dirfix")
V1C = os.path.join(SPIKE, "V1c_omniaudio")
sys.path.insert(0, V1B); sys.path.insert(0, os.path.join(SPIKE, "V1b_phase2"))
from scoring import doa_with_energy, load_gt_window  # noqa: E402
sys.path.insert(0, "<ROOT>/mmhoa/vid2spatial_v2/test/week12_spike")
from foa_doa import circ_span_deg  # noqa: E402

TAG = "fold4_room24_mix012_445"
CLIP = "fold4_room24_mix012"
SPLIT = "dev-test-sony"
F0, F1 = 445, 494          # 100 ms mocap frames of the scored window
T0 = 44.5                  # video time of first GT sample (s)
FRAME_S = 0.1

# --- FOA files on disk (all real decodes) ---
RAW_VISAGE = os.path.join(V1B, "foa", f"{TAG}.visage_sam2.foa.wav")
RAW_OMNI   = os.path.join(V1C, "foa", f"{TAG}.omni_wxyz.wav")   # best hyp for this seg
FIX_PRED   = os.path.join(V1B, "foa", f"{TAG}.resteer_pred.wav")  # deployable fix


def decode_series(path):
    foa, sr = sf.read(path, always_2d=True)
    az, el, energy, t = doa_with_energy(foa.T.astype(np.float64), int(sr))
    return az, energy, t


def gt_at(t):
    gt_az, _ = load_gt_window(CLIP, SPLIT, F0, F1)
    gi = np.clip(np.round(t / FRAME_S).astype(int), 0, len(gt_az) - 1)
    return np.asarray(gt_az)[gi]


def unwrap_deg(a):
    return np.degrees(np.unwrap(np.radians(a)))


# ---- decode everything ----
azV, eV, tV = decode_series(RAW_VISAGE)
azO, eO, tO = decode_series(RAW_OMNI)
azF, eF, tF = decode_series(FIX_PRED)
gtV = gt_at(tV)

# common time base = ViSAGe decode frames (all 5 s windows, ~99 frames)
t = tV
gt = gtV

# ---- figure ----
plt.rcParams.update({
    "font.size": 13, "axes.linewidth": 0.9,
    "font.family": "DejaVu Sans",
})
fig, ax = plt.subplots(figsize=(7.2, 3.1), dpi=220)

C_GT   = "#111111"
C_FIX  = "#2a9d8f"
C_VIS  = "#e63946"
C_OMNI = "#e9a13b"

# GT clean sweep (thick)
ax.plot(t, gt, color=C_GT, lw=3.0, label="Ground truth (mocap)", zorder=6)

# geometric re-steer fix (tracks GT)
ax.plot(tF, azF, color=C_FIX, lw=2.0, label="Geometric re-steer (fix)", zorder=5)

# raw generators over-spin: plot high-energy frames so noise floor doesn't dominate,
# but keep the wild excursion visible (thin, semi-transparent, small markers).
def plot_raw(ax, t, az, energy, color, label):
    thr = np.median(energy)
    hi = energy >= thr
    ax.plot(t, az, color=color, lw=0.9, alpha=0.35, zorder=3)
    ax.scatter(t[hi], az[hi], s=13, color=color, alpha=0.9, zorder=4,
               edgecolors="none", label=label)

plot_raw(ax, tV, azV, eV, C_VIS, "Raw ViSAGe (over-spin)")
plot_raw(ax, tO, azO, eO, C_OMNI, "Raw OmniAudio (over-spin)")

ax.set_xlabel("time (s)")
ax.set_ylabel("azimuth (deg)")
ax.set_ylim(-185, 185)
ax.set_yticks([-180, -90, 0, 90, 180])
ax.set_xlim(t.min(), t.max())
ax.axhspan(-185, 185, color="none")
ax.grid(True, alpha=0.25, lw=0.5)

# NOTE: no inline numeric annotation box. Numbers live in exactly ONE place --
# the LaTeX caption, sourced from fig_killer_data.json below. The previous
# annotation was a hard-coded literal (robust spans copied from the verdict)
# while the JSON dump was computed (raw min-max spans), so the two drifted apart
# by construction. Removing the box removes that whole class of drift.

# title removed 2026-09-07: it duplicated the LaTeX caption and cost figure height in the column

# clean legend order
handles = [
    Line2D([0], [0], color=C_GT, lw=3.0),
    Line2D([0], [0], color=C_FIX, lw=2.0),
    Line2D([0], [0], marker="o", color=C_VIS, lw=0, markersize=6),
    Line2D([0], [0], marker="o", color=C_OMNI, lw=0, markersize=6),
]
labels = ["Ground truth (mocap)", "Geometric re-steer (fix)",
          "Raw ViSAGe", "Raw OmniAudio"]
# legend outside the axes (2026-09-07): inside it hid the raw-generator excursions
ax.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.01), fontsize=9.2,
          frameon=False, ncol=4, columnspacing=0.9, handletextpad=0.4, handlelength=1.6,
          borderaxespad=0.0)

fig.tight_layout()
out = os.path.join(HERE, "fig_killer_doa_vs_time.png")
fig.savefig(out, bbox_inches="tight")
print("wrote", out)

# also dump the exact numbers used, for traceability
summary = dict(
    tag=TAG, clip=CLIP, split=SPLIT, win_f=[F0, F1], win_t=[T0, T0 + 5.0],
    # --- definition A: raw min-max (GT as sampled; estimates unwrapped) ---
    gt_span_deg=round(float(np.ptp(gt)), 1),
    visage_raw_span_deg=round(float(np.ptp(unwrap_deg(azV))), 1),
    omni_raw_span_deg=round(float(np.ptp(unwrap_deg(azO))), 1),
    # --- definition B: robust circular span (circ_span_deg, 5-95th pct about the
    # circular mean) -- THIS is the span/span-compression metric used by the
    # verdict tables and by the paper, so the caption quotes these. ---
    gt_span_robust_deg=round(float(circ_span_deg(gt)), 1),
    visage_span_robust_deg=round(float(circ_span_deg(azV)), 1),
    omni_span_robust_deg=round(float(circ_span_deg(azO)), 1),
    gt_endpoint_excursion_deg=round(float(gt[-1] - gt[0]), 1),
    files=dict(gt="STARSS23 metadata_dev", raw_visage=RAW_VISAGE,
               raw_omni=RAW_OMNI, fix=FIX_PRED),
    note="Per-exemplar spans only. *_raw_span_deg = raw min-max (estimates "
         "unwrapped); *_robust_deg = circ_span_deg (5-95th pct about the "
         "circular mean), which is the paper's/verdicts' span metric and the "
         "one the caption quotes. Authoritative AGGREGATE span-compression "
         "numbers are in the verdicts, not here. The figure carries no inline "
         "numeric annotation by design: the caption is the single source.",
)
with open(os.path.join(HERE, "fig_killer_data.json"), "w") as f:
    json.dump(summary, f, indent=1)
print(json.dumps(summary, indent=1))
