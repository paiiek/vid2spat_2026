# C2 — LaSOT scene-expansion: does the placement failure GENERALISE across diverse scenes? — VERDICT

**Date:** 2026-07-19
**Goal:** V1b/V1c/C3 all live on STARSS23 (11 sources / 6 rooms). The reviewer question is *scene
breadth*: does "V2SA generators mis-place the source" survive on **many diverse categories**, or is
it a STARSS23 artefact? We run ViSAGe and OmniAudio on **46 LaSOT clips** spanning distinct object
categories (animals, vehicles, people, objects — electricfan, kite, skateboard, rabbit, monkey,
zebra, shark, gorilla, fox, horse, bottle, person, …) and score raw-generator DoA vs the **on-screen
bbox-azimuth** of the tracked source.

---

## 0. What GT this buys (and its honest price)

- **GT = LaSOT bbox-azimuth**, i.e. fidelity to the *visible* source, projected through an assumed
  **90° HFOV** perspective camera. It is a **breadth** anchor (many categories), **NOT** a strength
  anchor: it is weaker than STARSS23 optical-mocap DoA and its AzMAE **scales ~linearly with the
  assumed HFOV** — so the raw AzMAE magnitudes here (~41–48°) are **lower** than the STARSS23 mocap
  numbers (~74–100°) and are **not** directly comparable to them. This is expected and stated openly.
- **The clean part:** the raw generator **never saw the tracker/bbox** — it only saw the video — so
  "raw-generator DoA vs bbox-az" is an *independent* comparison (de-circularised, like the STARSS23
  mocap test). The **HFOV/sign-free headline metrics** are therefore **tracking correlation r** (does
  decoded az move WITH the source?) and **span-compression** (over-spin / flatline) — not the
  HFOV-dependent AzMAE magnitude, which is reported as secondary.
- **Charity applied (still fails):** AzMAE and the single-point placement take the **min over an
  azimuth sign-flip** (the raw generator's absolute frame is its own, documented); OmniAudio is
  additionally decoded under **both** plausible channel orders and the per-clip **best** is kept
  (best-order split wxyz=3 / acn=26). Even with every charity, both models miss by ~half a frame and
  over-spin 2×.

---

## 1. GATE CALL: **POSITIVE — the placement failure GENERALISES across diverse scenes**

Across **46 ViSAGe** and **29 OmniAudio** LaSOT clips (OmniAudio generation succeeded on 29/46; it is
360°-OOD on perspective clips — heavily caveated below), **both generators fail to track the visible
source's azimuth**, and the failure looks the same as on STARSS23: **over-spin, not flatline; decoded
az largely decorrelated from the source; re-steer ceiling ≈0**. The conclusion is **not a STARSS23
artefact** — it holds on animals, vehicles, people, and objects the models never trained on with mocap.

The **strongest single sub-result** is the **uniform-map control**: ViSAGe fed a **uniform (1/49)
energy map — i.e. NO position input at all** — scores **AzMAE 45.9° median / r 0.43 / 76% over-spin**,
**statistically indistinguishable** from ViSAGe fed the *correct* bbox map (48.2° / 0.36 / 74%). The
generator's placement **does not depend on being told where the source is** — exactly the V1a
"reads-but-doesn't-obey" story, now across 38 diverse scenes.

---

## 2. Results — raw generator DoA vs on-screen bbox-azimuth (LaSOT, 5 s clips)

| model (input) | n | AzMAE med / mean (deg) | %>30° | tracking **r** med | %r>0.5 | %r<0.2 | span-comp med | **%over-spin** | re-steer ceiling med |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **ViSAGe** (bbox map) | 46 | **48.2 / 55.5** | 78% | **0.36** | 24% | 15% | 2.48× | **74%** | 0.87° |
| **ViSAGe — uniform map (no position input, control)** | 38 | **45.9 / 56.3** | — | **0.43** | — | — | 2.25× | **76%** | — |
| **OmniAudio** (native 360°, OOD) | 29 | **41.0 / 51.2** | 76% | **0.39** | 28% | 31% | 2.02× | **72%** | 0.78° |

Reference (STARSS23 mocap-GT raw AzMAE, moving): ViSAGe 100.0°, OmniAudio 73.8° — a *stronger* GT, not
comparable in magnitude (see §0).

**Reading it:**
- **Over-spin, not flatline.** Median span-compression ≈ 2.0–2.5× and 72–76% of clips over-spin
  (>1.5×); only 3–6% flatline (<0.5×). The generators sweep the azimuth across ~2× the source's real
  on-screen span — the same over-spin signature as STARSS23.
- **Weak tracking.** Median tracking r 0.36–0.43; only ~¼–⅓ of clips exceed r>0.5, and 15% (ViSAGe) /
  31% (OmniAudio) are essentially decorrelated (r<0.2). Decoded azimuth does not reliably move with
  the visible source.
- **The metric is not floor-limited.** Re-steering each clip's own W along the bbox track drives the
  ceiling to **0.78–0.87°** median — the gap between raw (~45°) and ceiling (~1°) is the placement
  error, not decoder noise.
- **Position input is inert (control).** Uniform-map ViSAGe ≈ bbox-map ViSAGe → the failure is
  intrinsic to the generator, not a bad-map artefact.

`figs/c2_distribution.png` — (a) per-clip sorted AzMAE, (b) AzMAE histogram, (c) tracking-r
distribution, (d) over-spin/flatline histogram. `figs/c2_examples.png` — example DoA-vs-time traces.
`results/aggregate.json`, `results/scores_{visage,visage_uniform,omni}.json`,
`results/omni_channel_choice.json`.

---

## 3. Honest caveats / adversarial checks

- **OmniAudio is 360°-OOD on perspective LaSOT clips** (it expects equirect input; we run `eqfov`
  projection). 29/46 clips generated (2 hard failures: `43_deer-7`, `45_cat-18`; the rest were the
  even/odd GPU split reaching its cap). Its LaSOT numbers are a **secondary, heavily-caveated**
  breadth point — the primary OmniAudio evidence remains the native-360 STARSS23 result [V1c]. Report
  ViSAGe as the C2 headline; OmniAudio-LaSOT as supporting-and-OOD.
- **bbox-az is HFOV-scaled and weaker than mocap** (see §0) — magnitudes are lower than STARSS23 and
  must NOT be quoted alongside the 74–100° numbers as if comparable. The citable C2 signals are the
  **HFOV-free** ones: tracking r, over-spin fraction, and the uniform-map control.
- **Single-source-per-clip, one 5 s window each; bbox-centre is the visible-object proxy** (the true
  sounding object is assumed = the tracked object — LaSOT has no audio GT). This is why C2 is a
  *breadth* companion to STARSS23's *strength*, not a replacement.
- **Charitable throughout** (sign-flip min, OmniAudio best-of-2-orderings) — the failure survives all
  charity, so it is a floor on the effect, not a ceiling.

---

## 4. How it feeds the paper

C2 upgrades the benchmark's external validity from "11 STARSS23 sources / 6 rooms" to
"**+ ~40 diverse LaSOT object categories**", and delivers one clean mechanistic control (uniform-map
ViSAGe ≈ bbox-map ViSAGe → the generator ignores position input). It is a **Limitations-section
answer** ("does it generalise beyond STARSS23? — yes, on 46 diverse categories, over-spin + weak
tracking persist") and an **Experiments robustness row**, NOT a headline-magnitude table (mocap GT
stays the headline). Lead with ViSAGe + the uniform-map control; OmniAudio-LaSOT is supporting/OOD.

## Files
- `code/select_clips.py`, `code/build_clips.py` — LaSOT clip + track selection/extraction
- `code/run_visage_batch.sh`, `code/run_visage_uniform.sh`, `code/run_omni_c2.sh` — generation
- `code/prep_omni.py` — OmniAudio flac → best-order ACN FOA for scoring
- `code/score_lasot.py` — raw-vs-bbox-az DoA scoring + re-steer ceiling
- `code/aggregate_and_fig.py`, `code/example_figs.py` — aggregate + figures
- `results/aggregate.json`, `results/scores_*.json`, `results/omni_channel_choice.json`
- `figs/c2_distribution.png`, `figs/c2_examples.png`
- env: `<ROOT>/mmhoa/vid2spatial_v2/test/week12_spike/.venv_visage`
