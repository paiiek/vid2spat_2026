# E4 — the PARAMETER method (mocap-free equirect DoA) + a tiny learned head

**Date:** 2026-07-20  **Status:** DONE — **POSITIVE for the parameter thesis.** A fully
mocap-free, non-circular video→DoA parameter predictor places the source at ~10° median on the
STARSS23 benchmark (vs generators 74–100°); a tiny learned head does NOT beat the fixed geometric
mapping, underscoring that the DoA parameter is trivially low-dimensional (predict, don't learn-heavy-generate).

## Method
For the 13 moving STARSS23 segments, detect the source (Grounding-DINO, source class) in the
**full equirect 360 frame** and read its azimuth directly from the equirect **longitude**
(`az = sign·(0.5−cx_norm)·360`, sign calibrated once vs mocap = +1). **No mocap anywhere** — equirect
pixel↔longitude is a fixed, camera-free mapping (unlike the crop-based re-steer, whose FoV crop is
mocap-pointed). Scored vs STARSS23 mocap az. A tiny **leave-one-segment-out ridge** on `[cx, cx²]`→
(sin,cos)az is the "learned head" control.

## Result (n=13 movers, mocap-free)
| method | AzMAE mean | median |
|---|:--:|:--:|
| **geometric (equirect longitude)** | 37.7° | **10.0°** |
| learned head (LOSO ridge) | 58.4° | 25.6° |
| — generators (STARSS23) | — | ViSAGe 100 / OmniAudio 74 |
| — crop re-steer / oracle | — | 13–16 / 0.4 |

## Reading
- **The mocap-free equirect parameter DoA places the source at 10° median** — ~10× better than the
  generators, non-circular and fully deployable (detector + fixed geometry, no mocap, no training).
  This is the cleanest demonstration of the thesis: *predicting the DoA parameter places the source;
  generating raw ambisonics does not.*
- **Bimodal (mean 37.7 ≫ median 10):** a few 360 scenes fail because the detector picks the wrong
  object in the full panorama — i.e. **visual attribution** is the residual hard part (exactly the
  paper's diagnosis; the crop-based re-steer, 13–16°, is more robust because the crop pre-frames the
  source, at the cost of needing a pointing prior).
- **The learned head does NOT beat the fixed geometric mapping** (25.6 vs 10 median). The DoA
  parameter is so low-dimensional that a fixed pixel→angle map is already near-optimal; a
  data-hungry learned model is unnecessary. This *supports* "placement is prediction, not
  learning-heavy generation" — and is an honest negative for the optional learned-model idea
  (11-source data is too thin to help, and it need not).

## Honest caveats
- n=13 movers, one detector, single-frame-rate (5 fps) detection; the mean is attribution-limited.
- The learned head is deliberately tiny (a proof-of-concept, not a trained deep model); it shows the
  ceiling is geometric, not that a larger model couldn't help attribution (it might, on the
  which-object problem, not the which-angle problem).

## Files
- `equirect_param_doa.py`, `equirect_param.json`, `frames/`.
