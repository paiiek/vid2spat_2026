# R1 — the input-free reference the paper never gave (2026-08-22)

**Question.** The paper says the generators mis-place by 65–95° AzMAE and that this is 3–6× a
15–20° per-frame floor. A cold reviewer asks the other direction: *bad relative to what?* A number
above a floor is not the same as a number above **chance**, and the paper never states chance.

**Method.** `chance_baseline.py`. Three input-free constant predictors over the exact C4 156-window
corpus, scored against per-frame STARSS23 mocap azimuth (`metadata_dev`, 100 ms grid), unweighted
over frames (the table is energy-weighted; for a *constant* predictor the weighting is immaterial,
and the direction of every comparison below is unchanged by it):

- **front** — always 0°, the panorama-centre prior See2Sound collapses to;
- **best constant** — the single azimuth minimising corpus AzMAE. This is an **oracle** constant
  (fit on the test corpus), so it is a *hard* bar: nothing that loses to it can be said to place sound;
- **uniform** — azimuth drawn uniformly on the circle, 200 draws.

**Result** (AzMAE °, ↓):

| set | n | front (0°) | best constant | (per-source) | uniform |
|---|---|---|---|---|---|
| all | 156 | 81.4 | **79.4** (at +19°) | 79.4 | 90.6 [80.1, 99.8] |
| moving | 15 | 75.5 | **66.6** (at −45°) | 65.8 | 92.0 |
| static | 141 | 82.1 | **79.4** (at +19°) | 79.0 | 90.5 |

**Against the generators** (Table 1, per-window):

| | moving | static |
|---|---|---|
| best constant | 66.6 | 79.4 |
| ViSAGe raw | 90.7 ❌ **worse than a fixed direction** | 95.7 ❌ |
| OmniAudio raw | 70.2 ❌ (ties/loses) | 61.4 ✅ clears it |

**Verdict — mixed, and the honest reading is worth more than the clean one.**

1. **ViSAGe is beaten by an input-free constant on both movers and statics.** It is not merely
   inaccurate; it carries no usable azimuth at all on this corpus. This is a stronger statement than
   anything currently in the paper and it costs nothing to make.
2. **OmniAudio does carry placement information on static sources** (61.4 vs 79.4). The paper's
   blanket "the generators do not place the source" over-reaches for OmniAudio-static. It does *not*
   over-reach on movers (70.2 vs 66.6 — a tie with a constant), which is the axis the paper's
   trajectory claim actually rests on.
3. Both raw aggregates sit **at or below** uniform-random (90.6), i.e. in the band between "random"
   and "a well-chosen constant" — which is exactly what a system with a front bias and no world
   grounding should score.

**Why this belongs in the paper.** A reviewer can compute row 1 in ten minutes from the released
per-window file and will read its absence as convenient. Stating it costs ~36 words, converts the
main result from "large error" to "no better than no input", and pre-empts the only cheap attack on
Table 1 that does not require new data. Conceding OmniAudio-static is the price and it is small: the
paper's mover/trajectory claims are untouched.

**Not claimed.** That the constant is available to a deployed system (it is fit on the test corpus).
That elevation behaves the same way (out of scope; §Bench).
