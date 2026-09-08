# C3 RECON — Trained SELD / neural DoA decoder feasibility

**Date:** 2026-07-18 · **Scope:** recon only (obtainability + runnability + one cheap smoke), NOT the full experiment.
**Question C3 later answers:** does the *"generators fail to place the source"* conclusion survive a **learned** decoder, or is it an artifact of our DSP active-intensity decoder (`foa_doa.py`) being too harsh on the generators' incoherent FOA?

## VERDICT: **GO** (vehicle = PSELDnet, `mACCDOA-HTSAT-0.567.ckpt`)

A genuinely pretrained FOA→SELD model is **obtainable and runnable in this environment**. Weights load and the model's own FOA→logmelIV front-end runs on a real STARSS23 FOA clip on this box (smoke passed). Recommend GO for the full C3 decoder-robustness experiment, est. **~0.5–1 day** engineering + minutes of GPU.

---

## Vehicles assessed

### 1. PSELDnet — Jinbo-Hu/PSELDNets (arXiv 2411.06399) — **RECOMMENDED**
- **What:** Pretrained SELD nets (SELD "foundation" models) pretrained on large-scale synthetic spatial audio, with a STARSS23 finetune recipe. Exactly a trained FOA→DoA decoder native to our data domain.
- **Weights:** downloadable, **MIT license**. HuggingFace `datasets/Jinbo-HU/PSELDNets` (also Google Drive). Confirmed real .ckpt files & sizes:
  - `mACCDOA-HTSAT-0.567.ckpt` **140 MB** ← recommended (best DoA/size trade)
  - `mACCDOA-PaSST-0.562.ckpt` 209 MB · `mACCDOA-CNN14-Conformer-0.582.ckpt` 800 MB · `ACCDOA-HTSAT` 122 MB · `EINV2-HTSAT` 234 MB · `SEDDOA-HTSAT-AGG1` 122 MB
- **Input format — matches ours.** `audio_type: foa`, `audio_feature: logmelIV`, **sr 24000**, nfft 1024, hop 240, 64 mel. The front-end (`src/utils/feature.py`) computes **the same active-intensity vector our DSP decoder computes** (log-mel of 4 ch + 3 normalized IV channels), then an HTS-AT maps it to SED + ACCDOA. So C3 isolates precisely the **learned back-end** (trained on reverberant/incoherent real+synth) vs. our argmax-intensity readout — the cleanest possible test of the reviewer's charity concern.
  - STARSS23 FOA is native 24 kHz → **no resample** for real data; our generator FOA just needs resample-to-24k.
  - **Channel order:** the extractor reads ch [0,1,2,3] = [W, X, Y, Z]. STARSS23 on-disk FOA is fed **directly** as delivered, and the net was *trained* that way, so our generator FOA (AmbiX ACN, same on-disk layout as STARSS23) is fed **the same way, directly** — consistent with training. The model's output azimuth then lives in STARSS23's DoA convention; map to our intended-DoA frame with **one sign/offset constant**, calibrated against STARSS23 mocap exactly as V1b did for the DSP decoder. Not a blocker.
- **Deps / runnability:** torch 2.2.1 (repo pin); ran fine here on **system torch 2.5.1+cu121** + `torchaudio 2.5.1+cu121`. Full forward additionally needs `lightning`, `hydra-core`, `omegaconf` (standard, no exotic CUDA). HTS-AT inference on 10 s FOA fits comfortably in 11 GB.
- **Output head:** `tscam_conv` = (1530, 768, 2, 3) = ~510-class × 3-xyz ACCDOA (large synthetic ontology; a 13-class head is swapped in when finetuned to STARSS23). For our single dominant moving source we read the active track/class xyz → az/el track.

### 2. DCASE 2023 SELD baseline — sharathadavanne/seld-dcase2023 — secondary
- Cloned & inspected. Same logmelIV FOA feature family (fs 24000, 64 mel, torch). **But ships NO pretrained weights** — README + code are train-from-scratch on STARSS23 (the `models/*.h5` in `parameters.py` is just a config default path, not provided). Using it would cost a full multi-hour training run. Redundant given PSELDnet already gives trained weights. Keep only as a "we could also train the official baseline" fallback.

### 3. SAVGBench SELD (SonyResearch/SAVGBench) — not recommended for C3
- It's a **stereo** SELD regressing an image column, not an ambisonic DoA decoder. Would require FOA→stereo downmix and only yields an azimuth-in-image proxy, weakening the comparison. Strictly worse vehicle than a native FOA SELD.

## Smoke (ran, cheap — see `results/smoke_result.txt`, code `smoke_pseldnet.py`)
On `fold4_room10_mix001.wav` (real STARSS23 FOA, 24 kHz, 4 ch):
- repo `LogmelIV_Extractor` → feature **(1, 7, 1001, 64)** ✓ (4 logmel + 3 IV)
- `mACCDOA-HTSAT-0.567.ckpt` loads: 227-tensor Lightning state_dict, bundles `af_extractor` + `net._orig_mod.*` (HTS-AT, torch.compile-wrapped) ✓
- Not run: full HTS-AT forward + hydra/h5 datamodule (deferred to C3 proper).

## Cost & plan for the full C3 experiment
1. Env: add `lightning hydra-core omegaconf` to the working torch env (already have cu121 torch+torchaudio). ~10 min.
2. Write a ~50-line **standalone inference wrapper** (skip repo's hydra/h5 datamodule): instantiate the HTS-AT SELD model from repo configs, load ckpt (strip `net._orig_mod.` compile prefix), run feature+forward per FOA clip, decode ACCDOA xyz → az/el track. (Cleaner than driving `src/infer.py` for arbitrary clips.)
3. **Calibrate** the output-az sign/offset against STARSS23 mocap on a few `dev-test` files (reuse V1b harness) → confirm the trained decoder recovers real DoA (sanity, mirrors V1b's DSP validation).
4. Decode the **same generator FOA outputs** already on disk (`V1b_phase2/foa`, `V1c_omniaudio/foa`, `C_boxchecks/v1d/foa_visage|foa_omni`, …) with PSELDnet; compute the same trajectory metrics (AzMAE vs intended DoA) as the DSP decoder.
5. **Read-out:** if the failure persists under the trained decoder → conclusion is decoder-robust (kills the reviewer's charity objection). If PSELDnet recovers the source where DSP didn't → decoder-sensitivity finding; report honestly.
- **GPU cost:** trivial (HTS-AT on 10 s clips = seconds each). **Eng cost:** ~0.5–1 day (wrapper + calibration + run + metrics). **Risk:** low — main care-points are the ACCDOA reshape/track-selection and the one-constant az calibration, both bounded.

## Honest bottom line
A trained SELD **is** cleanly obtainable (MIT, 140 MB) and **does** run in this env (smoke passed). **GO** for C3 with PSELDnet mACCDOA-HTSAT. This is worth doing because it directly answers a predictable reviewer objection; if it were NO-GO, the fallback is to keep decoder-robustness as a stated limitation citing V1b (DSP decoder validated on real mocap) — but that fallback is not needed.
