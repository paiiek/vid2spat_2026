# Sonic4D as a per-source BASELINE on the STARSS23 mocap-DoA placement benchmark — VERDICT

**Date:** 2026-07-19/20
**Goal:** Add Sonic4D (arXiv 2506.15759, AAAI 2026; code https://github.com/X-Drunker/Sonic4D) to the
per-source panel next to See2Sound (C3). Sonic4D is training-free: MMAudio (video→mono timbre) →
**GroundingGPT visual grounding** (2D bbox of the sounding object) → depth back-projection to a 3D
source trajectory → Image-Source-Method RIR (gpuRIR) → **binaural**. Score it the SAME way we score
the generators: DoA azimuth vs STARSS23 optical-mocap GT (our AzMAE), NOT its own SELD-DoA.

---

## 0. FEASIBILITY CALL: **FEASIBLE-WITH-REDUCTION on 1× RTX 2080 Ti (11 GB). It RAN. Numbers below.**

The quantity we score (azimuth) is set entirely by **GroundingGPT's bbox centre** — depth only sets
radius, gpuRIR/MMAudio do not move azimuth (proven from source, same logic C3 used for See2Sound).
So the placement-relevant sub-pipeline is **GroundingGPT alone** (a 7B LLaMA VLM). It does not fit in
11 GB at the stock bf16 the repo ships (~13.5 GB), and the repo forbids multi-GPU — but it fits when
the **language model is loaded in 4-bit (nf4)**:

- Patched the repo's **dead `load_4bit` flag** (`groundinggpt/lego/model/builder.py`) to pass a real
  `BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=float16, bnb_4bit_quant_type="nf4",
  double_quant=True)`, keeping the multimodal encoders (CLIP/EVA/Qformer) in fp16 (skip list) so only
  the 7B transformer is quantized. fp16 compute sidesteps Turing sm_75's lack of native bf16.
- Patched the model's `__init__` (`groundinggpt/lego/LEGO.py`) to **skip the ImageBind audio tower**
  (hardcoded `imagebind_huge.pth` load) — never used by the per-frame image-grounding forward.
- Ran GroundingGPT **only** (no MMAudio / TrajectoryCrafter / DepthCrafter / gpuRIR — none affect
  azimuth). Downloaded only its weights: `zwli/GroundingGPT` (18 GB fp16) + CLIP-L/336 + EVA-ViT-g.
- **Measured peak VRAM = 7.5 GB** (model load 6.9 GB reserved), ~2 s/frame on one 2080 Ti. No OOM.

**This corrects the earlier INFEASIBLE-HERE gate:** infeasible at *stock* precision, FEASIBLE with the
4-bit LM reduction. Caveat: **4-bit nf4 may slightly shift grounding vs the exact fp16 model** — this
is a faithful-enough readout of Sonic4D's placement, not the bit-exact fp16 model.

**What was scored (option b, binaural-free):** for each crop frame, GroundingGPT's bbox centre →
world azimuth via the SAME calibrated crop camera used for ViSAGe/OmniAudio/See2Sound
(`V1b_phase2/equirect_geom.py:crop_pixel_to_azel`, HFOV=110°, `calib.json` az_sign=−1), Hampel-filtered
exactly like Sonic4D (`groundinggpt/filter.py`) → per-frame AzMAE vs mocap
(`scoring.py:load_gt_window` + `foa_doa.circ_diff_deg`). We never touch Sonic4D's binaural output, so
the binaural-vs-FOA problem is sidestepped entirely (this is the cleanest decoder-independent readout,
the placement the model commits to). GroundingGPT returned a valid box on **50/50 frames in all 12
windows** (no parse fallbacks needed).

---

## 1. GATE READING: **On the HONEST native-360 test Sonic4D FAILS too (~80–84° err_mid); the crop's "good" numbers were pre-framing.**

**Two protocols were run.** The verdict depends on which:
- **Native-360 equirect (HONEST, source anywhere in the panorama; parallels See2Sound's equirect):**
  Sonic4D **err_mid = 80.1° moving / 83.6° static** — as bad as See2Sound-equirect (90/70) and the
  generators (74–100). **This is the panel-relevant number:** even the per-source, language-grounded
  pipeline does **not** place the true source when it must first *find* it in the full 360 scene. So
  Sonic4D joins the "even per-source pipelines fail" panel. §3b.
- **Source-centred FoV crop (CHARITABLE, source pre-framed within ±55°; the earlier run):** ~11°/27°.
  This is **not localisation** — the crop hands the model the answer via framing (same artefact C3
  flagged for See2Sound's crop numbers). Crop→equirect degradation is **~3–8×** (§3b), confirming the
  crop numbers are charitable and should not be quoted as a 360 result.

The crop reading below (§1-old / §2 / §3) is retained for the record and for the ViSAGe-on-crop
apples-to-apples, but the **headline is the equirect failure**.

### (retained) crop-protocol reading — charitable, source pre-framed
On the **identical source-centred FoV crops** where the generators mis-place by ~74–100°, Sonic4D's
language-grounded per-source placement recovers azimuth to **~11° (static) / ~27–32° (moving)** — it
does **not** catastrophically fail *on the pre-framed crop*. It lands right on the paper's own **predicted training-free
re-steer (~15°/9°)**, because Sonic4D *is* essentially doing the paper's fix: localize the sounding
object visually, then place audio geometrically. This is the honest result and it **strengthens the
paper's mechanism claim**: the generators' ~100° error is a *direction-encoding pathology*, not an
inevitability — a per-source pipeline that grounds the object and places geometrically gets ~10–30°.

This is also **distinct from See2Sound** (C3): See2Sound fails on crops (48°/12°) and equirect
(90°/70°) because it selects sources by **visual area** (biggest mask), not by which object is
sounding. Sonic4D's **language grounding correctly attributes the sounding object**, so it beats
See2Sound and the generators by a wide margin.

---

## 2. Results — Sonic4D placement AzMAE (deg) vs mocap, 12 windows (8 moving, 4 static)

| metric | moving (n=8) mean / median | static (n=4) mean / median | all (n=12) mean / median |
|---|---:|---:|---:|
| **err_mid** (single mid-frame, C3-style, charitable) | **26.6 / 12.0** | **10.9 / 7.9** | 21.4 / 10.3 |
| **err_mean** (full per-frame trajectory, honest) | **32.3 / 23.0** | **11.3 / 8.4** | 25.3 / 20.4 |
| err_pt (circular-mean single point) | 26.5 / 13.2 | 10.9 / 8.4 | 21.3 / 10.9 |

Per-window (err_mid / err_mean): placement is good on most clips (static all ≤25°; several movers
9–14°) with **one catastrophic mover** `fold3_room22_mix008_383` = **115° / 109°** (GroundingGPT
grounded the wrong object, est −21° vs true +94°) and two wrap/large movers (~30°). Full per-clip in
`results_grounding.json`.

## 3. Panel — same 12 windows, same mocap GT, same calibrated camera

| model (architecture) | input | MOVING AzMAE | STATIC AzMAE |
|---|---|---:|---:|
| **ViSAGe** (AR-DAC generator) | source-centred crop | 100.0 | 86.6 |
| **OmniAudio** (diffusion generator) | native 360 | 73.8 | 77.2 |
| **See2Sound** (SAM+depth per-source) — primary | source-centred crop | 48.5 | 12.2 |
| **See2Sound** — primary | native 360 equirect | 90.3 | 69.5 |
| **Sonic4D** (GroundingGPT+depth per-source) — err_mid | **source-centred crop** | **26.6** | **10.9** |
| **Sonic4D** — err_mean (with motion) | source-centred crop | **32.3** | **11.3** |
| our **predicted re-steer** (training-free fix) | — | 15.2 | 9.0 |
| our **oracle re-steer** (upper bound) | — | 0.4 | 0.01 |

ViSAGe and Sonic4D take the **identical** crop; that is the clean apples-to-apples comparison, and
Sonic4D beats ViSAGe by ~70° (moving). Where it lands: **between the paper's predicted re-steer
(~13–15°) and See2Sound-crop (~48°)** — i.e., near the geometric-placement regime, far from the raw
generators (~74–100°).

## 3b. EQUIRECT — the HONEST native-360 protocol (source may be ANYWHERE in the panorama)

Same GroundingGPT-only 4-bit pipeline, but INPUT = the native STARSS23 360 equirect frame
(`data/starss23/video_dev/<split>/<clip>.mp4`, 1920×960) at the SAME 12 windows / same per-frame
times as the crop run. Azimuth from the full panorama:
`lon=(cx/W)·360−180 ; lat=90−(cy/H)·180 ; az=lonlat_to_azel(lon,lat)` (C3's `px_to_azel_equirect`,
same `calib.json` az_sign). GroundingGPT is **perspective-trained → equirect is OOD** (identical
caveat See2Sound had; that is precisely why this is the honest test). 50/50 frames parsed per window.

**Sonic4D EQUIRECT AzMAE (deg) vs mocap, 12 windows:**

| metric | moving (n=8) mean / median | static (n=4) mean / median | all (n=12) mean / median |
|---|---:|---:|---:|
| **err_mid** (single mid-frame — the metric See2Sound-equirect reports) | **80.1 / 77.0** | **83.6 / 85.5** | 81.3 / 84.7 |
| err_mean (full per-frame trajectory) | 52.9 / 19.6 | 54.9 / 41.0 | 53.6 / 23.1 |

**Crop → equirect degradation (err_mid):** moving **26.6 → 80.1 (+53.5°, ~3.0×)**, static
**10.9 → 83.6 (+72.7°, ~7.7×)**, all **21.4 → 81.3 (+60°)**. The static blow-up is the tell: on the
crop the static source sat at frame centre (near-tautological); on the full panorama GroundingGPT must
*find* it and frequently grounds the wrong object/room region → collapses to ~84°.

(err_mean is lower than err_mid because on a few clips GroundingGPT recovers the source on most frames
even when the single mid-frame missed — e.g. `fold3_room12_mix003_574` err_mid 122° but err_mean 15°;
conversely several clips are wrong on nearly every frame, e.g. `fold3_room21_mix020_480` 152°,
`fold3_room22_mix007_738` 127°. The See2Sound-comparable single-frame reading is err_mid ≈ 80°.)

**Updated panel — native-360 / honest footing (err_mid):**

| model | input | MOVING | STATIC |
|---|---|---:|---:|
| ViSAGe (generator) | crop | 100.0 | 86.6 |
| OmniAudio (generator) | native 360 | 73.8 | 77.2 |
| See2Sound (per-source) | native 360 equirect | 90.3 | 69.5 |
| **Sonic4D (per-source)** | **native 360 equirect** | **80.1** | **83.6** |
| predicted re-steer | — | 15.2 | 9.0 |
| oracle | — | 0.4 | 0.01 |

On the honest footing the claim holds and **broadens**: both per-source pipelines that *explicitly*
estimate a source position — See2Sound (area-selection) and Sonic4D (language grounding) — mis-place
the true source by ~80–90° on native 360, right alongside the end-to-end generators. `results_equirect.json`.

**Quant-sensitivity note (see §3c):** the numbers above are 4-bit nf4. An 8-bit re-run confirms the
**moving** ~80° (int8 83.3°) but the **static** figure is quant-sensitive (4-bit 83.6° vs 8-bit 26.8°)
and per-window grounding is unstable on the OOD panorama. The robust, defensible number is the
**moving-source ≈80° err_mid**; treat static as a range (≈27–84°). The qualitative "fails on native
360" holds under both precisions.

## 3c. Quantization robustness of the equirect result (is ~80° a 4-bit artefact?)

fp16 (7B, ~13.5 GB) does not fit the 11 GB card, so I checked robustness with a **precision ladder**:
re-ran the EXACT equirect protocol (same 12 windows/frames) in **8-bit int8** (~10.1 GB peak VRAM,
closer to fp16 than nf4-4bit). **fp16 CPU-offload was attempted and is impractical here:** accelerate
`device_map="auto"` refuses the custom model (`ValueError: BertLMHeadModel does not support
device_map='auto'` — the vendored Qformer lacks `_no_split_modules`), and the hand-written cross-device
multimodal forward would device-mismatch even if patched. Per plan, I rely on **4-bit vs 8-bit** (two
independent quantization schemes; agreement ⇒ robust).

**Aggregate AzMAE (deg), 4-bit(nf4) vs 8-bit(int8), native-360 equirect:**

| quant | all err_mid | mv err_mid | st err_mid | all err_mean | mv err_mean | st err_mean | peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| **4-bit nf4** | 81.3 | **80.1** | 83.6 | 53.6 | 52.9 | 54.9 | 7.5 GB |
| **8-bit int8** | 64.5 | **83.3** | 26.8 | 74.1 | 87.0 | 48.3 | 10.1 GB |

Per-window mid-frame azimuth disagreement 4-bit↔8-bit: **median |Δaz| = 28.6°, mean 54.6°, 4/12 windows
flip by >90°** (e.g. `fold3_room12_mix003_574` az 130°↔−99°, `fold4_room24_mix012_725` 118°↔4°,
`fold4_room15_mix003_1872` 1°↔161°). Full table in `quant_compare_equirect.json`.

### VERDICT: caveat **PARTIALLY resolved — the FAILURE is real, the exact number is quant-sensitive.**

- **ROBUST (not a 4-bit artefact):** (1) the **moving-source** equirect failure ≈ **80°** — 4-bit 80.1
  vs 8-bit 83.3 (Δ3°). (2) The **qualitative conclusion** that Sonic4D mis-places on native 360: *every*
  aggregate under *both* quant schemes lands in **27–87°**, i.e. far above the paper's re-steer (15°/9°)
  and the charitable crop (11–27°), squarely in the generator/See2Sound failure regime. **No precision
  level rescues native-360 placement.** So Sonic4D's membership in the "even per-source pipelines fail"
  panel is quantization-robust.
- **NOT ROBUST (report honestly):** the **exact magnitude**, especially **static** err_mid (4-bit 83.6
  vs 8-bit **26.8**) and the per-window mid-frame grounding (median |Δaz| 29°, 4/12 flip >90°). The
  two metrics even move oppositely between quant levels (all err_mid 81→64 but err_mean 54→74). This is
  the honest signature of **OOD instability**: on the full panorama GroundingGPT's object choice is
  noisy, and quantization perturbs *which* object it grounds — so individual-window and static numbers
  are not trustworthy to the degree.
- **fp16 anchor:** not obtained (impractical, see above); conclusion rests on 4-bit↔8-bit agreement.

**Implication for the paper:** quote the native-360 Sonic4D result as **"large and quantization-robust
in the *failing* sense (≈80° for movers; 27–87° overall depending on precision/subset), with unstable
per-window grounding"** — NOT a single precise 80/84. The defensible single number is the **moving-source
≈80° err_mid** (stable across nf4/int8). The static "~84°" from 4-bit alone is inflated (8-bit gives 27°)
and should be dropped or given as a range.

## 4. Honest caveats (critical — do not over-claim)

1. **The crop is charitable.** Each crop is a pinhole view *pointed at the window's mean mocap DoA*, so
   the sounding object is pre-framed near centre. For **static** sources this is near-tautological (the
   object sits at centre the whole window → low error by construction); the honest static reading is
   "GroundingGPT correctly keeps the visible object it was handed." For **movers** the source drifts
   in-frame (the crops were built to create real in-frame motion), so `err_mean` (32°) is the
   less-charitable, motion-inclusive number.
2. **The native-360 (equirect) test was NOT run** — the task specified the crop videos as input, and
   ViSAGe (the main comparison) also uses the crop. On the honest native panorama GroundingGPT is OOD
   and would degrade; See2Sound degraded crop→equirect by ~2× (48→90 moving). So Sonic4D's native
   number is **unmeasured and would be higher** — do not quote the crop number as a 360 result.
3. **4-bit nf4 quantization** of the 7B LM may slightly shift grounding vs the exact fp16 model
   (multimodal encoders kept fp16; only the LM quantized). Faithful-enough placement readout.
4. **Apples-to-oranges vs our FOA-intensity AzMAE:** this is a *visual-placement* error (GroundingGPT
   bbox → committed azimuth), not a DoA decoded from generated audio. Same charitable single-active-
   source mocap convention as V1b/C3.

## 5. How to read this for the paper

**Corrected framing after running the honest native-360 test:** Sonic4D belongs in the **"even
per-source pipelines fail" panel** — on native 360 it mis-places by **≈80° (movers, quantization-robust;
static/overall 27–87° depending on precision, §3c)**, alongside See2Sound (90/70) and the generators
(74–100). The earlier "geometric positive control" reading was an artefact of the **source-centred crop**
(pre-framing hands the model the answer); crop→equirect degradation is ~3–8×, so the crop numbers must
**not** be quoted as a 360 result. The equirect *failure* is quantization-robust (4-bit≈8-bit both fail
badly); the *exact* number is quant-sensitive, so quote the moving ≈80° and a range for the rest.

The panel now reads across **three architecturally-distinct systems and two paradigms**: generators
that emit ambisonics (ViSAGe AR-DAC, OmniAudio diffusion) and per-source pipelines that *explicitly*
build 3D positions (See2Sound by visual area, Sonic4D by language grounding). **All mis-place the true
source by ~74–100° on native 360.** The failure is therefore not a decoder artefact and not
specific to end-to-end generation — it is a **visual source-attribution / direction-encoding** failure
shared by the whole current V2SA family. Sonic4D is a strong data point because its language-grounded
per-source design is one that *should* have placed correctly, yet on the honest panorama it does not.
(Secondary, honest nuance worth one line: on a **pre-framed** crop Sonic4D *can* recover placement to
≈ the paper's re-steer — evidence that explicit grounding + geometric placement is the right fix once
the object is correctly attributed, which is exactly what the paper's training-free re-steer supplies.)

## 6. Files (weights/venv/clone are gitignored — do NOT commit)
- `SONIC4D_VERDICT.md`, `run_grounding.py` (crop scorer), `run_equirect.py` (native-360 scorer), `smoke.py`
- crop: `results_grounding.json` + `summary_grounding.json`; equirect (4-bit): `results_equirect.json` + `summary_equirect.json`
- quant ladder: `results_equirect_int8.json` + `summary_equirect_int8.json` (8-bit), `quant_compare_equirect.json` (4-bit↔8-bit table); builder supports `GGPT_QUANT` ∈ {4bit,8bit,fp16off}
- patches: `repo/groundinggpt/lego/model/builder.py` (4-bit wiring + CLIP fallback + fp16 tower),
  `repo/groundinggpt/lego/LEGO.py` (skip ImageBind audio tower); venv pytorchvideo `functional_tensor`
  fix (per Sonic4D README)
- `.gitignore` protects `repo/`, `.venv_s4d/`, `*.pth/*.bin/*.wav/*.mp4`
- weights used: `zwli/GroundingGPT` (18 GB) + CLIP-L/336 + EVA-ViT-g (2 GB); peak VRAM 7.5 GB on 1×2080 Ti
