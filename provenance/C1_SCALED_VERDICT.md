# C1-scaled — the real-objective instrumentation at full population size — VERDICT

**Date:** 2026-08-08
**Why.** The paper's title claims the training objective *does not reward placement*. That claim
rested on C1's `n=12`, where the headline statistic was "oracle lower-loss in 7 of 12 segments".
At `n=12` with per-segment `|Δ|` scatter of ~50%, the minimum detectable effect at 80% power was
**82% of the loss** — i.e. the experiment could not have detected a reward even if a large one
existed. That is absence of evidence, and it was carrying the title.

**Question.** Is `n=12` a data limit or an arbitrary subset — and if the latter, does the null hold
when the experiment is actually powered?

## GATE CALL: **GO — the title survives and is now earned.** The null holds at 13–15× the sample
size, and ViSAGe turns out to give a *significant directional* result that `n=12` had misread as flat.

---

## 1. Feasibility (the blocking question, answered first)

`n=12` was **an arbitrary hand-picked subset, not a data limit**. Every artefact needed was already
on disk for the full population:

| requirement | OmniAudio | ViSAGe |
|---|---:|---:|
| segment metadata (`seg_*.json`) | 156 | — |
| raw generated FOA | 156 | 183 |
| oracle re-steer FOA | 156 | 182 |
| cached video features (metaclip eq + fov) | 156 | n/a |
| **complete, all requirements met** | **156** | **182** |

No generation, no re-steering, no new data: pure forward passes on cached artefacts.
Wall-clock on two idle 2080 Ti: **ViSAGe 22 min, OmniAudio 14 min** (plus a one-off ~24 min to
load OmniAudio's 16.4 GB checkpoint from cold cache).

**More noise draws would not have helped.** The loss is already averaged over a 19-point `t`-grid ×
4 noise draws, *paired* (identical noise for raw and oracle). The ~50% scatter is between-segment
content variance, not sampling noise, so `n` was the only available lever. It was available.

## 2. Faithfulness — the scaled run reproduces the published numbers exactly

The loss math was not touched (same `t`-grid, same paired noise, same seed, same W-RMS
normalisation, same deterministic VAE mean latent). Only the segment list changed.

- OmniAudio, shared segment `fold3_room12_mix003_574`: raw 851.6 / oracle 373.7 / −56.1% /
  latent-rel 136% — **bit-identical** to the `n=12` run.
- OmniAudio, original-12 subset extracted from the scaled run: **7/12 oracle-lower, mean +20.7%,
  median −17.5%, sd 101.6** — the published `n=12` numbers, reproduced.
- ViSAGe, original-12 subset: +3.97% vs +3.89% on the full 182.

The point estimates were right all along. What `n` bought is **precision**, not a different answer.

## 3. Results

### ViSAGe — DAC-RVQ codec objective, `n = 12 → 182`

| | n=12 | **n=182** |
|---|---:|---:|
| oracle-LOWER (would reward correct placement) | 1/12 | **12/182 (6.6%)** |
| mean Δ | +3.94% | **+3.89%** |
| median Δ | +3.71% | **+4.20%** |
| 95% CI on mean | [+1.79, +6.15] | **[+3.43, +4.35]** |
| sign test / Wilcoxon | p=0.006 / 0.016 | **p<0.001 / p<0.001** |
| MDE @80% power | 3.1% | **0.66%** |
| token-target movement W/Y/Z/X | ~2 / 98 / 98 / 98% | **2.4 / 98.4 / 97.7 / 98.0%** |

5th percentile of the per-segment distribution is **−0.24%**: essentially the entire distribution
sits above zero. **Correcting placement makes ViSAGe's codec objective consistently *worse*, in
170 of 182 segments.** `n=12` read +3.9% as "~flat"; it is not flat, it is a small, extremely
consistent penalty. The gradient that exists points *away* from correct placement.

W token disagreement of 2.4% confirms W was held identical raw-vs-oracle, so placement is the only
manipulated variable; YZX at ~98% reproduces the "target moves enormously" finding.

### OmniAudio — latent rectified-flow denoising MSE, `n = 12 → 156`

| | n=12 | **n=156** |
|---|---:|---:|
| oracle-LOWER | 7/12 (58%) | **80/156 (51%)** |
| sign test | p=0.774 | **p=0.810** |
| Wilcoxon (paired Δ) | p=0.85 | **p=0.311** |
| median Δ | −17.5% | **−2.8%** |
| **loss ratio oracle/raw (log scale)** | — | **1.032×, 95% CI [0.894, 1.190]×**, p=0.671 |
| Wilcoxon on log-ratio | — | **p=0.907** |

**The 7/12 was small-sample wobble; the true value is a coin flip at 51%.**

⚠️ **Do not quote the mean percent-change.** The per-segment `%` distribution has skew **4.4**
(bounded at −100% below, unbounded above), so its mean (+65.5%) and its CI ([+29.9, +101.2]%,
which excludes zero) are artefacts of the right tail, not a real effect — the median is −2.8% and
every rank-based test is flatly null. Percent-change of a ratio quantity must be analysed on the
**log scale**, where the answer is unambiguous: the oracle's loss is **1.03× the raw's, CI
[0.89, 1.19]**.

## 4. What changed for the paper

1. **The title is earned.** `n=12` supported only "we could not detect a reward". `n=156` supports
   **"if a reward exists it is bounded within 0.89–1.19× of the loss"** — a quantitative absence,
   which is what "does not reward" needs to mean.
2. **The two models must be reported separately.** The draft's "the oracle is lower-loss in only
   7 of 12 segments" is an OmniAudio-only statistic placed immediately after a sentence describing
   both models, so it reads as covering ViSAGe too. ViSAGe now has its own, stronger, opposite-signed
   result and must carry it.
3. **`n=12` disappears from Limitations**, along with "establishing the absence of a consistent
   reward, not its required size" — the size is now bounded.

## 5. Caveats that must survive into the paper

- ViSAGe's quantity is **codec reconstruction fidelity**, a component of the token-CE objective,
  **not the CE itself**. C1's original exclusion still stands and still must be stated: evaluating
  ViSAGe's CE against its own logits on its own sample is structurally confounded by
  self-consistency, so it was deliberately not run.
- **We do not explain the +3.9% sign.** Why correct placement should make the codec's job slightly
  harder is unattributed. The paper's claim needs only the absence of a reward, so the safe
  statement stops at *"no reward; if there is a gradient it points the wrong way"* — the sign should
  not be load-bearing.
- OmniAudio's objective is still reconstructed from the released sampler convention, unchanged
  from C1.
- Single seed throughout, unchanged from C1.

## Files
- `code/omniaudio_rf_loss_scaled.py`, `code/visage_dac_loss_scaled.py`
- `results/omniaudio_rf_loss_scaled.json` (n=156), `results/visage_dac_loss_scaled.json` (n=182)
- `results/omniaudio_scaled.log`, `results/visage_scaled.log`
- the `n=12` originals are untouched: `results/omniaudio_rf_loss.json`, `results/visage_dac_loss.json`
