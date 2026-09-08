# C1 - Do the diagnosis's findings hold on the models' REAL training losses? - VERDICT

**Date:** 2026-07-18
**Goal.** The A-diagnosis proved the *reported/omni* quality objectives (multi-res STFT,
log-mel, AST/FAD) are blind to source placement, but it used **proxies**, not the models'
actual training losses. A reviewer's sharpest objection: *"those aren't the losses ViSAGe and
OmniAudio were trained on."* C1 instruments the **real training objectives** and re-runs the
raw (mis-placed ~86 deg) vs oracle-re-steer (correct ~0.3 deg) comparison on them.

## GATE CALL: **PARTIAL / REFINED - the diagnosis holds in its correct form, but C1 REFUTES the naive "the real loss is invariant to placement" claim and forces a more precise mechanism statement.**

Two things are true, and both must be stated:

1. **The REPORTED evaluation metrics are exactly blind** (unchanged from A, now contextualised as
   "the numbers V2SA papers rank models on"): the 86 deg fix moves omni multi-res STFT by
   **-0.002%**, omni log-mel **-0.008%**, AST/FAD-basis embedding **-0.003%**, set-level **FAD
   +0.001%**. Invisible.
2. **The models' REAL training losses are 4-channel objectives and are NOT invariant** - their
   *targets* move enormously with placement: ViSAGe's per-channel DAC-token CE **target moves ~98%**
   on the directional channels; OmniAudio's diffusion **target (VAE latent) moves ~126%** of its own
   scale. **So it is FALSE to say "fixing placement doesn't change the training loss."** It changes a
   lot. What it does *not* do is **reward** correct placement: correcting placement produces **no
   consistent reduction** in either loss. This is the refined, defensible mechanism.

The paper's claim must therefore be stated as **"the objective provides no gradient that rewards
correct placement"** (reported metrics exactly blind; full training losses move but sign-randomly /
content-dominated), **NOT** "the training loss is invariant to placement."

---

## 1. What was instrumented (exact modules)

### ViSAGe - real objective = per-channel DAC-RVQ token CrossEntropy
- Loss site: `visage/repo/modeling/visage.py:702-733` - `nn.CrossEntropyLoss(label_smoothing)`
  summed over `num_rvq*4 = 36` codebooks (9 RVQ x 4 FOA channels), targets = DAC token indices.
- `energy_map` is an **encoder INPUT** (`visage.py:130-131`, a 7x7 saliency bump), **not a loss
  term** -> placement-agnostic by construction (it carries no DoA; verified structurally).
- The token space is DEFINED by DAC 44.1 kHz, 9 RVQ, **per-channel independent** streams
  (`run_visage_foa.py:210-232`). We instrument that exact codec.
- Code: `code/visage_dac_loss.py` (venv `.venv_visage`). Results: `results/visage_dac_loss.json`.

### OmniAudio - real objective = latent rectified-flow denoising MSE
- Config `V1c_omniaudio/code/OmniAudio/configs/v2a_foa.json`: `diffusion_objective="rectified_flow"`,
  4-ch oobleck VAE pretransform (latent_dim 64), 24-layer DiT.
- Loss reconstructed from the repo's own sampler convention (`sample_discrete_euler` /
  `sampling.sample_rf`, `x = x + dt*model(x,t)`): `z0 = VAE.encode(FOA)`,
  `x_t = (1-t)z0 + t*noise`, `target = noise - z0`, `loss = MSE(DiT(x_t, t, cond), target)`.
- Ran the **actual DiT** conditioned on each clip's **actual cached video features**
  (`metaclip-huge-eq` = video_360 global, `metaclip-huge-fov` = video_fov add-cond), identical for
  raw and oracle. Deterministic VAE **mean** latent (pre-sampling) to isolate placement from the
  VAE's stochastic sampling (determinism floor verified = 0.0000).
- Code: `code/omniaudio_rf_loss.py` (venv `.venv_omniaudio`). Results: `results/omniaudio_rf_loss.json`.

All FOA W-RMS-normalised (matching `A_diagnosis.rms_norm_by_w`) so W is identical raw-vs-oracle and
the only difference is placement (removes the re-steer's `W_oracle = W_raw/sqrt2` loudness confound;
confirmed: ViSAGe W-token disagreement drops to ~3%).

## 2. Results - raw vs oracle on the SAME 12 segments

| quantity | raw->oracle change | reading |
|---|---:|---|
| **A proxies (reported/eval metrics)** | | |
| omni multi-res STFT | **-0.002%** | invariant |
| omni log-mel | **-0.008%** | invariant |
| AST emb (FAD basis) | **-0.003%** | invariant |
| set-level FAD | **+0.001%** | invariant |
| full-4ch STFT (A's adversarial) | **+14.2%** | moves, WRONG sign |
| **ViSAGe REAL loss (DAC-token CE)** | | |
| codec-recon *fidelity* (per-ch, confound-free) | **+3.9%** | ~flat |
| CE *token target* movement (Y,Z,X) | **~98%** | target moves a lot |
| synth fixed-energy azimuth sweep: recon-loss CV over full circle | 11.9% | direction-dependent via per-ch energy |
| (control) DAC preserves DoA over sweep | AzMAE 5.6 deg | codec DOES carry direction |
| **OmniAudio REAL loss (diffusion MSE)** | | |
| diffusion *target* (VAE latent) movement | **+126%** | target moves a lot |
| diffusion loss value (mean over 12) | **+3.1%** (median -17.5%) | no clean signal |
| oracle-LOWER (would reward correct) | **7/12 segs** | sign-random |
| per-seg \|Δ\| median | **~50%** | content-dominated noise |

DoA actually fixed: **85.9 deg -> 0.31 deg** (AzMAE), same segments.

## 3. Reading (adversarially honest)

- **The reported metrics really are blind** (0.00%). This is the load-bearing fact for the paper and
  it survives on the metrics the field trains-adjacent to and *reports*: FAD and mono/omni spectral
  distances are functions of the omnidirectional content, invariant to DoA.
- **The full training losses are NOT invariant.** Both are genuinely 4-channel and their targets move
  98% (ViSAGe token target) / 126% (OmniAudio latent target) under the placement fix. **Anyone
  claiming "the model's real loss doesn't change when you fix placement" would be wrong** - so we do
  not claim it.
- **But the movement is not a reward for correctness.** OmniAudio: correcting placement lowers the
  diffusion loss in only **7/12** segments, mean **+3%** (median -17%), with **~50% per-seg scatter**
  that swamps any placement effect - i.e. the loss is dominated by content/instance differences, not
  by whether the source is correctly placed; it neither cleanly rewards nor is invariant to placement.
  This mirrors A's own **full-4ch STFT (+14%, wrong sign)**. ViSAGe: codec-reconstruction *fidelity*
  is ~flat (+4%) and its only spatial *conditioning* is a DoA-free saliency map, so even though the
  CE token target moves, the model has no input that disambiguates direction and no fidelity gradient
  toward it.
- Net mechanism (corrected): a correctly-placed generation earns **no lower training loss** than a
  mis-placed one - the reported metrics are exactly blind, and the full multichannel losses, though
  placement-sensitive, give no consistent gradient rewarding correct placement. That is why
  motion-blindness survives training.

## 4. What I could NOT instrument (and why - no substitutions)

- **ViSAGe's end-to-end CE with the model's own logits** (teacher-forced CE of raw-tokens vs
  oracle-tokens): **structurally confounded** and deliberately NOT run. `raw` IS the model's own CFG
  sample, so teacher-forcing the model's logits against raw-derived tokens gives an artificially LOW
  CE (self-consistency), biasing the test toward "prefers raw" for reasons that have nothing to do
  with placement. There is no unbiased way to evaluate ViSAGe's CE with logits on a self-generated
  output; I report the codec-level quantities (fidelity + token-target movement) instead and say so.
- **ViSAGe's DAC adversarial + full multi-scale-mel training loss**: the DAC discriminator weights
  are not shipped; I used the codec's multi-scale log-mel + waveform L1 + the VQ commitment/codebook
  losses it returns. The adversarial term is per-channel-magnitude-driven like the rest, but it was
  not measured - flagged, not proxied-and-relabelled.
- **OmniAudio absolute loss scale**: config `scale=1.0` (no latent normalisation), so the loss lives
  at ~O(500). That magnitude is the model's genuine training scale, but it makes per-seg values
  noisy; I lead with the scale-free target-movement (126%) and the oracle-lower fraction (7/12), not
  the absolute number.

## 5. Honest caveats

- **n = 12** segments, single seed. Effect *directions* (0.00% reported vs 98-126% target movement)
  are large; the OmniAudio loss-value comparison is genuinely **noisy/inconclusive** (that is itself
  the finding - the loss carries no clean placement signal).
- **Circularity (OmniAudio):** `raw` is the DiT's own output, which should bias its denoising loss
  LOW; that oracle is still lower in 7/12 (median -17%) is within the noise and, if anything, hints
  the physically-valid re-steer is marginally easier to denoise - reported plainly, not spun.
- **Video conditioning** uses the first 40 (of 80) cached frames to align to the 5 s window; it is
  identical for raw and oracle, so it cancels in the paired Δ.
- **W-RMS normalisation to isolate placement:** correct for the omni/latent comparison; for the raw
  waveform codec it required per-channel in-range peak-norm to avoid clipping (documented in code).

## 6. Bottom line

C1 **hardens** the paper's second contribution where it counts - the **metrics V2SA papers report
and rank on are exactly blind to an 86 deg placement error (0.00%)** - and it **honestly corrects**
the mechanism statement: the models' *full training losses are not invariant* (their targets move
~98-126%), but **correcting placement earns no lower loss** (OmniAudio 7/12, mean ~0, sign-random;
ViSAGe fidelity-flat + DoA-free conditioning). Frame the diagnosis as **"the objective provides no
gradient rewarding correct placement,"** not "the loss is invariant." With that wording the
diagnosis is earned on the REAL objectives; with the old wording a reviewer instrumenting the DAC
tokens or the VAE latent would find them moving and the claim would break. **GO, with corrected
framing.**

## Files
- `code/visage_dac_loss.py`, `code/omniaudio_rf_loss.py`, `code/compare_and_fig.py`
- `results/visage_dac_loss.json`, `results/omniaudio_rf_loss.json`, `results/comparison.json`
- `figs/fig_c1_real_losses.png`
