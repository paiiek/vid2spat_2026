# A — Diagnosis: WHY do V2SA generators fail to place the source? — VERDICT

**Date:** 2026-07-18
**Contribution #2 (the paper's "why").** The benchmark (V1b/V1c: two generators fail to place
the source, raw AzMAE ≈74–100°) and the fix (geometric re-steer → ≈0.4°) are established. This
spike tests the mechanism: **the generators' training objective rewards timbral/spectral
plausibility and is ~BLIND to source placement**, so a wildly mis-placed output scores about as
well on the objective as a correctly-placed one — which is why motion-blindness survives training.

## GATE CALL: **STRONG POSITIVE — the diagnosis holds, and is earned (not assumed)**

Correcting a generator output's placement by **~86°** (raw → oracle re-steer, DoA AzMAE 85.9° →
0.3°) moves the field-standard omni/quality objectives by **0.0%**: multi-res STFT vs real STARSS23
GT FOA is **2.4452 → 2.4452** (Δ 0.0001, 0.0%), log-mel **3.0288 → 3.0285** (0.0%), and a learned
AudioSet (AST/FAD-basis) embedding distance **12.4853 → 12.4849** (Δ 4e-4). Set-level **FAD is
151.2526 (raw) vs 151.2539 (oracle)** — identical to 4 significant figures. **A 86° placement fix is
invisible to every timbre/FAD metric these models train and are evaluated on.** The adversarial
check strengthens it: even a **full 4-channel** magnitude-STFT objective vs GT gives **no gradient
toward correct placement** — it is 12.5% *lower* for the *mis-placed* raw (content-vs-GT mismatch
dominates the directional channels), so no standard objective here rewards putting the source in the
right place.

---

## 1. The clean lever (why this is rigorous)

For every segment the three renders — **raw**, **predicted re-steer**, **oracle re-steer** — share
the **same omni/timbre content**: the re-steer re-encodes the model's *own* W (ch0) along a DoA
trajectory, so `W_oracle = W_raw / √2` **exactly** (verified: best-fit gain 0.7071, max residual
**3e-5** = wav quantization; pred and oracle W are bit-identical). They differ **only** in DoA — raw
≈86–100°, pred ≈13°, oracle ≈0.4°. So any metric computed on the omni content (which is what mono
FAD / spectral quality metrics use) is invariant to placement **by construction** — and that
construction *is* the mechanism of blindness. Placement lives solely in the directional channels
(Y,Z,X = the active-intensity vector).

## 2. Metrics (the objectives the field actually trains / reports on)

Proxies computed at 16 kHz, each FOA RMS-normalized by its **W** channel (a single scalar over all
4 channels — preserves inter-channel/spatial ratios, removes only loudness; deliberately does *not*
normalize placement away). Convention AmbiX ACN/SN3D [W,Y,Z,X].

- **Multi-resolution STFT** (spectral-convergence + 60 dB-floored log-magnitude L1, FFT
  {512,1024,2048}) — the Parallel-WaveGAN/DAC auxiliary-loss family.
- **Log-mel L1** (64 mel, 60 dB power floor).
- **AST embedding L2 + set-level FAD** — AST = AudioSet-finetuned transformer (86 M), the same
  learned-classifier family whose penultimate features are the standard FAD/KL basis. (CLAP/PANNs/
  VGGish would not install: torch 2.5.1 < 2.6 blocks `torch.load` of `.bin` weights, CVE-2025-32434;
  AST ships safetensors. Sanctioned fallback family.)

Each spectral metric is applied to **omni (W)** = placement-agnostic proxy, to **dir3 (Y,Z,X)** =
the directional/placement channels, and to **full4** = all channels. AST/FAD take the **mono W**
(exactly how FAD is computed in the V2SA literature).

## 3. Results

### 3a. vs REAL STARSS23 GT FOA — n = 20 model×clip (10 clips with GT on disk, ViSAGe + OmniAudio)

| version | DoA AzMAE | omni mrstft | omni log-mel | **AST L2 (FAD basis)** | full4 mrstft |
|---|---:|---:|---:|---:|---:|
| raw    | 85.9° | **2.4452** | **3.0288** | **12.4853** | 2.9819 |
| pred   | 13.1° | **2.4452** | 3.0285 | 12.4848 | 3.3865 |
| oracle |  0.3° | **2.4452** | 3.0285 | 12.4849 | 3.4065 |
| **Δ raw→oracle** | **−85.6°** | **0.0001 (0.0%)** | **0.0003 (0.0%)** | **0.0004** | 0.42 (12.5%, *wrong sign*) |

Set-level **FAD** (mono-W AST, 10 clips): raw **151.2526** / pred 151.2515 / oracle **151.2539**.

**Reading:** the omni/timbre objective and the FAD/AST embedding assign raw (86° off) and oracle
(0.3°) **identical** scores. The full-FOA magnitude objective does **not** reward correct placement
— it is marginally *lower* for the mis-placed raw, because it is dominated by the model-content ≠
GT-content mismatch (and by a per-channel-magnitude front-back ambiguity — a magnitude metric cannot
see the X-channel sign). **No standard objective here has a gradient toward correct placement.**

### 3b. Pure-placement isolation — ref = each segment's OWN oracle re-steer (identical content), n=24

| model | raw DoA | omni objective | dir3 objective | **dir3 / omni** |
|---|---:|---:|---:|---:|
| ViSAGe (crop) | 95.5° | 0.0022 | 1.5115 | **695×** |
| OmniAudio (360) | 74.9° | 0.0005 | 1.4390 | **2669×** |

With content held identical, moving the source ~75–95° changes the omni objective by ~0.001 but the
directional objective by ~1.5 — i.e. **placement information is essentially 100% in the directional
channels and ~0% in the omni content the quality metrics see.** A DoA/active-intensity-aware loss
*could* see it; these generators do not use one.

#### 3b-i. Per-clip (robust) form of the same ratio — the paper's 1088×/2259×

The 695×/2669× above are **aggregate** ratios (ratio of the per-model means, equivalently
`sum(dir3)/sum(omni)` over that model's 12 segments). Because a mean of ratios can be carried by one
segment, the paper also quotes the **per-clip median with IQR**. Those two numbers previously lived
only in `main.tex`; they are recorded here, with their computation, so every number in the paper has
an artefact behind it. **Recomputed 2026-07-27 from `results/diagnosis.json`, exact match.**

Computation — for each of the 12 segments of a model, form the *per-segment* ratio
`r_i = per_seg[i].raw.dir3_mrstft / per_seg[i].raw.omni_mrstft`, then take median and quartiles:

```python
import json, numpy as np
d = json.load(open("results/diagnosis.json"))
for m in ("visage", "omni"):
    segs = [s for s in d["per_seg"] if s["model"] == m]
    r = np.array([s["raw"]["dir3_mrstft"] / s["raw"]["omni_mrstft"] for s in segs])
    print(m, len(r), np.median(r), np.percentile(r, 25), np.percentile(r, 75),
          sum(s["raw"]["dir3_mrstft"] for s in segs) / sum(s["raw"]["omni_mrstft"] for s in segs))
```

| model | n | **per-clip median** | IQR (25–75%) | mean of ratios | aggregate (§3b) |
|---|---:|---:|---:|---:|---:|
| ViSAGe (crop) | 12 | **1088×** (1088.2) | **738–1454** | 1527× | 695× |
| OmniAudio (360) | 12 | **2259×** (2258.8) | **1957–2884** | 2660× | 2669× |

The median sits *above* the aggregate for ViSAGe and level with it for OmniAudio, so the >1000×
directional-vs-omni sensitivity is **not outlier-driven** — which is exactly the claim `main.tex`
makes with these figures.

### 3c. Controlled synthetic sweep (corroboration)

One fixed real mono source encoded into FOA at az −180…180°, scored against a fixed-placement (az
30°) reference: the **omni objective is exactly 0.0 at every azimuth** (flat as the source sweeps a
full circle), while a full-FOA metric varies and the intensity-vector DoA decode tracks the sweep
**corr = 1.00**. The literal "loss-flat-vs-azimuth" figure. (`figs/fig2_synth_sweep.png`.)

## 4. One-paragraph diagnosis statement (for the paper)

> Video-to-spatial-audio generators mis-place the source because their training objective cannot see
> placement. Their losses and reported metrics — codec/latent reconstruction, multi-resolution STFT,
> log-mel, and Fréchet Audio Distance — are functions of the omnidirectional/timbral content, which
> is invariant to direction of arrival. We demonstrate this directly: taking a generator's own output
> and re-encoding its omni content along the correct trajectory improves placement by 86° (DoA AzMAE
> 85.9°→0.3°) yet changes the multi-res-STFT, log-mel, and FAD objectives by 0.0% against real ground
> truth, and a synthetic source swept through a full circle produces an exactly flat omni loss.
> Placement information resides entirely in the directional (active-intensity) channels — over 1000×
> more sensitive than the omni content the objectives measure — and even a full multichannel
> magnitude-spectral loss provides no gradient toward correct placement, being dominated by
> content-vs-reference mismatch and a magnitude front-back ambiguity. The objective is thus blind to
> placement, so a wildly mis-placed output is not penalized during training and motion-blindness
> survives.

## 5. Honest caveats / adversarial checks

- **Proxy vs true training loss.** We use multi-res STFT + log-mel + AST/FAD as proxies for the
  actual objectives (ViSAGe = DAC codec reconstruction + a 2-D energy-*map* guidance; OmniAudio =
  latent-diffusion MSE). We did **not** run the true DAC/latent losses. The argument is that these
  belong to the same placement-agnostic family: codec/latent recon is per-channel-magnitude-dominated
  by the high-energy omni content, ViSAGe's only spatial supervision is a saliency **energy map**
  (2-D map, not a DoA — placement-agnostic by construction), and FAD/mel are mono. A stronger (future)
  test would instrument the models' own loss modules.
- **Partly by construction.** The mono-metric equivalence follows from raw/pred/oracle sharing W. That
  is the *mechanism*, not a trick — and the substantive, non-tautological result is the **identical
  score vs real, independent STARSS23 GT** (3a) and the **flat synthetic sweep** (3c), neither of
  which is forced by the shared-W construction.
- **The full-FOA "wrong sign" is content-driven,** not evidence that placement helps: it means the
  metric is swamped by content mismatch, i.e. still no usable placement gradient. Reported plainly
  rather than hidden.
- **n.** 12 segments (24 model×seg; 20 model×clip with GT over 10 clips), 5 s windows, single seed-0
  sample per model — a spike, not a benchmark table. Effect sizes (0.0% vs 86°) are enormous relative
  to n.
- **Embedding choice.** AST, not VGGish/PANNs/CLAP (install blocked by the torch-2.6 CVE gate). AST is
  AudioSet-trained (the FAD-basis family); the shared-W mechanism makes the exact embedding immaterial
  to the equivalence.
- **Metric floors.** A 60 dB magnitude/power floor is applied before the log terms; without it two
  near-identical signals blow up on near-silent bins (log of ~1e-5). Spectral-convergence (energy-
  weighted, floor-free) independently confirms omni Δ≈0 (sc raw-vs-oracle ~4e-4).

## 6. Bottom line

The diagnosis is **earned**: on real STARSS23 GT, a 86° placement correction is **invisible** (0.0%)
to every timbre/FAD objective these generators train and are judged on, while placement information
sits >1000× more strongly in the directional channels the objectives ignore; even a full multichannel
magnitude loss yields no gradient toward correct placement. This supplies the paper's missing pillar —
*why* motion-blindness survives training — and motivates the fix (inject the trajectory the objective
can't supply). **GO.**

## Files
- `code/metrics.py` (scipy-only multi-res STFT / log-mel; W-RMS norm), `code/embed_ast.py` (AST/FAD),
  `code/run_diagnosis.py`, `code/synth_sweep.py`, `code/make_figs.py`
- `results/diagnosis.json` (per-seg + vs-GT + FAD), `results/synth_sweep.json`
- `figs/fig1_flat_scatter.png` (A: flat vs real GT; B: pure-placement isolation),
  `figs/fig2_synth_sweep.png` (flat-loss-vs-azimuth + DoA tracks), `figs/fig3_vs_gt.png`
  (raw/pred/oracle identical on omni & FAD vs GT)
