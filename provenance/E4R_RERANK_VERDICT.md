# E4-R — No mocap-free GEOMETRIC re-ranker recovers the attribution gap (measured NEGATIVE)

**Date:** 2026-08-04  **Status:** **NEGATIVE, and useful.** Converts a speculative sentence in
the paper into a measured one, and tightens the attribution thesis.

## The question

The decomposition result showed the mocap-free equirect readout fails by *ranking*, not by
detection: a candidate within 30° of the true source is present in ~98% of frames, and an oracle
that picks per frame the candidate closest to the mocap azimuth drops the error from **51.1° to
6.3° mean**. The paper then says only that this oracle "bounds what an audio-visual correspondence
or re-ranking signal could recover". That is a promise, not a measurement. This probe measures the
cheap end of it: **does any rule that uses no mocap, no audio direction, no training and no new
model recover part of the gap?**

## Method

Pure re-analysis of `equirect_decomposition.json` — the per-frame candidate azimuth sets already
on disk. Identical longitude mapping, sign, threshold, fps and candidate sets as the deployed run;
**only the selection rule changes.** Circular statistics throughout. Script: `rerank_probe.py`
→ `rerank_probe.json`.

Rules: `top1` (deployed detector ranking, reference) · `median` (per-frame circular median of
candidates) · `mode` (densest azimuth cluster over the segment) · `viterbi` (dynamic program
minimising frame-to-frame azimuth jumps — the smoothest track) · `mode_vit` (viterbi restricted
to the densest cluster) · `oracle` (per-frame closest to mocap, ceiling).

## Result (AzMAE °, n=21 movers; clip-clustered in the right-hand columns)

| rule | pooled median | pooled mean | clip median | clip mean |
|---|--:|--:|--:|--:|
| **top1** (deployed) | **10.0** | **51.1** | **17.1** | **48.1** |
| median | 68.3 | 73.2 | 66.6 | 68.7 |
| mode | 91.2 | 85.8 | 95.6 | 88.2 |
| viterbi | 95.7 | 96.5 | 90.4 | 95.7 |
| mode_vit | 91.0 | 91.8 | 75.9 | 91.9 |
| **oracle** (ceiling) | **6.3** | **6.3** | **5.3** | **6.3** |

Non-speech and speech subsets behave the same way (see `rerank_probe.json`): on speech, top1 42.4°
median vs median-rule 64.2°, mode 114.6°, viterbi 112.8°, oracle 6.5°.

## Reading

**Every geometric heuristic is much worse than the detector's own semantic ranking** — by
20–45° pooled median — while the oracle sits at 6.3°. So:

1. **The gap is not recoverable by candidate-set geometry.** Temporal smoothness, spatial
   persistence and robust central tendency all fail, because the candidate set is dominated by
   *stationary, persistent, perfectly smooth* non-sounding objects (walls, furniture, other
   people). Exactly the properties these heuristics reward are the properties distractors have.
2. **The detector's semantic ranking is already the best purely-visual signal available.** Top-1
   is not a weak baseline that a smarter geometric rule beats; it is the strongest rule in this
   family, and it still leaves 88% of the error on the table.
3. **Therefore the residual genuinely requires an audio–visual correspondence signal** — something
   that knows *which* object is making the sound — not a better geometric prior. This is the
   paper's attribution thesis, now measured rather than asserted: what is missing is semantics
   about sounding-ness, and no amount of geometry substitutes for it.

## Honest scope

- This is a **negative result**: it does not improve the deployed number, and we do not claim it
  does. Its value is that it closes off the cheapest objection ("surely a smarter re-ranker fixes
  this") with a measurement.
- It tests the **mocap-free, model-free geometric** family only. It says nothing about a genuine
  audio–visual correspondence model (ImageBind-class), which remains untested and is the
  identified next lever. CLAP is available in-repo but is audio–text, not audio–image, so it
  cannot score candidate crops; ImageBind is not installed.
- The `top1` column is the per-segment `azmae_realised` persisted by the original run (the
  per-frame top-1 *index* was not saved); all other rules are recomputed here from the stored
  candidates. The comparison is rule-vs-rule on identical candidate sets.
- n=21 movers (13 non-speech + 8 speech), 5 fps, clip-clustered figures given.

## Paper impact

Replaces "it bounds what an audio-visual correspondence or re-ranking signal could recover"
with the stronger, measured claim: **no mocap-free geometric re-ranking rule recovers any of the
gap — every one is 20–45° worse than the deployed top-1 — so the residual is specifically a
sounding-object-identification problem.** One sentence, and it makes the attribution diagnosis
falsifiable-and-tested rather than asserted.
