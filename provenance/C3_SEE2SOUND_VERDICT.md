# C3 — See2Sound as a 3rd model on the STARSS23 mocap-DoA placement benchmark — VERDICT

**Date:** 2026-07-19
**Goal:** Add See2Sound (SIGGRAPH'24, "Zero-Shot Spatial Environment-to-Spatial Sound") as a
third model to the vid2spatial placement panel. See2Sound is the ONE baseline that *explicitly*
builds per-source 3D positions and places audio there, so it is the model that *should* place the
source correctly. Test it on the SAME 12 STARSS23 windows / same optical-mocap DoA GT used for
ViSAGe (V1b Phase-2) and OmniAudio (V1c).

---

## 0. FEASIBILITY CALL: **FEASIBLE HERE** for the placement verdict (ran on 1× RTX 2080 Ti, 11 GB)

The "~40 GB VRAM" headline is about running the **full** See2Sound (which also *generates* the
audio with CoDi). But **See2Sound's placement — the only thing this benchmark measures — is
completely decoupled from the heavy generative model**, and that placement stack fits trivially on
one 11 GB card. Concretely, from See2Sound's own source (`see2sound/inference.py`):

- **Placement** = `SamAutomaticMaskGenerator` → keep the `num_audios` **largest-area** masks
  (`inference.py:489`) → each source's 3D position = its mask **bbox centre** + monocular depth
  (`inference.py:498-505,571-576`, the `points` array).
- **CoDi** (the ~11 GB-of-fp16-weights piece) only synthesises each source's **timbre**; monocular
  **depth** only sets each source's **radial distance**. **Neither changes a source's azimuth on the
  viewing sphere.** So the azimuth See2Sound assigns to each source is a pure function of SAM's
  bbox-centre pixel — reproducible with SAM alone (ViT-H, ~2.5 GB) at zero quality compromise.

I therefore ran See2Sound's **exact** placement front-end (SAM ViT-H + biggest-area selection +
bbox-centre → 3D position, its *exposed per-source positions*) and read each placed source's world
azimuth through the SAME calibrated equirect/crop camera used for the ViSAGe/OmniAudio re-steer.
Peak VRAM ≈ 3 GB; no OOM; 12 windows in minutes.

**On running the FULL pipeline (CoDi 5.1 generation):** feasible here too but only with a code patch
— `load_codi()` moves all four CoDi checkpoints (encoders 2.9 + text 3.9 + audio 0.9 + video 3.4 =
**~11 GB fp16**) to a single `.cuda()`, which alone meets/exceeds the 11 GB card. Image→audio needs
only encoders + audio-diffuser (**~3.7 GB**); the text+video diffusers (7.3 GB) are dead weight and
can be dropped, which fits. **I did not run it, because it cannot change the placement verdict**
(proven CoDi-independent above) and the task explicitly timeboxes the feasibility gate. A ≥24 GB GPU
would run the stock full pipeline unmodified if actual 5.1 audio artefacts are ever wanted.

**Format correction (matters):** See2Sound does **not** output ambisonics/FOA — it outputs **5.1
surround** synthesised by `pyroomacoustics` RIR (`inference.py:367-431`). So the `foa_doa.py`
decoder is **N/A**; the correct, decoder-independent placement readout is its **exposed per-source
3D positions**, which is exactly what I scored. (Aside: its 5.1 mic geometry is non-physical — L/R
front channels are placed along the ±depth axis, `inference.py:370-377` — so the *rendered* 5.1 is
even more broken than the position readout; verdict is based on the charitable position readout.)

---

## 1. GATE CALL: **STRONG POSITIVE for the panel — even the per-source pipeline FAILS to place the source**

On the fair 360 test (native equirect, source may be anywhere — parallels OmniAudio), See2Sound's
**primary placed source azimuth is pinned to ≈0° (front) in all 12 windows**, regardless of the true
DoA. Its primary-source **AzMAE = 90° (moving, n=8) / 70° (static, n=4)** — as bad as ViSAGe and
worse than OmniAudio. Even its **best-of-3** sonified regions miss by **64° / 51°** (3–4× the ~15–18°
reverb decoder floor). The apparent "success" on source-centred crops is an **input artefact**, not
localisation (see §4). So the model that was *supposed* to place the source correctly does not — and
we know the mechanistic reason: **it selects sources by visual AREA, not by which object is
sounding.** This is the strongest possible panel outcome.

---

## 2. Results — See2Sound placement AzMAE (deg) vs mocap, same 12 windows

| protocol | subset | **primary** (biggest mask) mean / median | **best-of-3** mean / median |
|---|---|---:|---:|
| **equirect** (fair 360 test) | moving n=8 | **90.3 / 100.0** | 63.9 / 62.2 |
| **equirect** | static n=4 | **69.5 / 48.4** | 50.9 / 41.6 |
| **equirect** | all n=12 | **83.4 / 70.9** | 59.6 / 46.0 |
| crop (source-centred, ~55° bounded — charitable) | moving | 48.5 / 15.9 | 19.9 / 13.6 |
| crop | static | 12.2 / 1.9 | 5.4 / 1.9 |

**The smoking gun (equirect):** the biggest SAM mask is always a wall/floor/ceiling spanning
13–35 % of the panorama; its bbox centre lands at the horizontal centre → az 0. Per-window primary
placed azimuth: `0.1, 0.1, 0.1, 0.1, -2.2, 0.1, -0.8, 1.1, 0.1, 0.1, -0.9, 1.2` — every one within
±2.2° of front, while true az ranges over ±174°. In the clearest case
(`fold3_room12_mix003_574`, true az −107°), all three top masks' bbox-centre-x = **960.0 px = exactly
W/2** (`figs/sam_overlay_fold3_room12_mix003_574.jpg`). Primary error ≈ |true az| by construction:
See2Sound carries **zero azimuth information about the sound source** on a full scene.

## 3. Three-model panel (same 12 windows, same mocap GT, same energy/DoA convention)

| model (architecture) | MOVING raw AzMAE | STATIC raw AzMAE |
|---|---:|---:|
| **ViSAGe** (autoregressive-DAC, FoV crop) | 100.0 | 86.6 |
| **OmniAudio** (latent diffusion, native 360) | 73.8 | 77.2 |
| **See2Sound** (per-source SAM+depth+CoDi, native 360) — primary | **90.3** | **69.5** |
| **See2Sound** — best-of-3 (most charitable) | **63.9** | **50.9** |

`figs/three_model_panel.png` (grouped bars), `figs/equirect_placement_scatter.png` (placed-az vs
true-az: See2Sound row pinned to y≈0).

## 4. Why the crop numbers look "good" — and why they are NOT localisation

The crop protocol feeds See2Sound the SAME 110° FoV crop **centred on the source** that ViSAGe got
(V1b). A source-centred crop spans az ∈ [true−55°, true+55°], so **any** placement inside the frame
is ≤55° off *by construction* — the crop hands the model the answer via framing. Even so, movers
still average **48.5° primary** error, and one window flips to the wrong side (167°). The crop
"success" is the pre-centring, not audio-grounded localisation; it is reported only for ViSAGe parity
and is explicitly a weak upper-bound test. The **equirect** protocol is the honest one.

## 5. How the panel now reads (for the paper)

The placement-blindness finding is now demonstrated across **three architecturally-distinct
recent V2SA systems** and — crucially — across **two paradigms**:
- **generators** that emit ambisonics end-to-end: **ViSAGe** (AR-DAC) and **OmniAudio** (diffusion),
  which over-spin / mis-encode the direction;
- a **per-source assembly pipeline** that *explicitly* estimates 3D positions and renders to them:
  **See2Sound**, which pins the dominant source to front because it picks the **biggest visual
  region**, not the sounding object.

So the claim does **not** narrow to "only generators fail." It **broadens**: *"current
video-to-spatial-audio models — whether they generate ambisonics directly or explicitly place
per-source audio in 3D — do not place the true sound source; the failure is not an artefact of the
generative decoder but of visual source attribution."* See2Sound is the strongest single data point
because it is the design that *most* should have worked. (Note: See2Sound's per-source design is a
natural place to *insert* the paper's training-free geometric re-steer — feed the correct DoA as the
source position instead of the biggest-mask centre.)

## 6. Honest caveats / adversarial checks

- **n is small** (8 moving + 4 static, 5 rooms), single mid-frame per window (See2Sound is
  image-based; a mover is scored at the frame it "sees" — the most charitable single-frame reading,
  no motion penalty). Same spike-scale caveat as V1b/V1c.
- **Equirect is OOD for a perspective-trained model.** Mitigation: reported alongside the
  perspective source-centred crop, and the crop is *more* charitable (source pre-framed) yet movers
  still miss by ~48° primary. The front-collapse is a property of "biggest-area mask on a wide
  image," not merely equirect distortion.
- **Placement is CoDi/depth-independent** (proven from source): azimuth = f(bbox-centre-x) only, so
  running SAM alone is a faithful, not degraded, reproduction of See2Sound's placement. I did not run
  CoDi's 5.1 generation; it cannot move the azimuth. Full-pipeline 5.1 artefacts would need the UNet
  trim (11 GB card) or a ≥24 GB GPU.
- **Format:** 5.1 surround, not FOA — scored via exposed per-source positions (paper's stated
  mechanism), the decoder-independent readout; `foa_doa.py` does not apply.
- **Convention:** same calibrated equirect/crop camera (`equirect_geom.py`, calib az_sign=−1) and
  same mocap GT loader as the ViSAGe/OmniAudio results — directly comparable, no hidden convention.

## Files
- `run_placement.py` (See2Sound placement front-end + scoring), `make_figs.py`
- `results/placement.json` (per-window placed sources + errors, both protocols)
- `figs/three_model_panel.png`, `figs/equirect_placement_scatter.png`,
  `figs/sam_overlay_fold3_room12_mix003_574.jpg`
- `frames/*.equirect.jpg` (native mid-frames), `frames/*.crop.jpg` (V1b centred crops)
- `.venv_s2s` (torch 2.5.1+cu121, segment-anything), `cache/sam_vit_h.pth`
- `code/see2sound_pkg/` (vendored See2Sound source, for the code-path citations above)
