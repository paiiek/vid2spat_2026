# Multi-embedding placement-invariance FAD test — VERDICT

**Date:** 2026-07-19
**Goal:** Harden the A-diagnosis headline — *"correcting an ~86° placement error
(raw → oracle re-steer) moves the timbre/FAD objective ~0.0%"* — by reproducing it
with **CLAP + PANNs + VGGish** instead of AST alone. The reviewer risk this closes:
*"0.0% is an AST artifact; FAD is normally VGGish/CLAP."*

## Verdict: POSITIVE — blindness holds across ALL four embeddings.

Every embedding backend (VGGish, PANN-CNN14, CLAP, and a re-run of AST), under
**torch 2.13 (≥2.6, so the CVE-2025-32434 `.pth`/`.bin` load block is lifted)**,
gives the same answer: a maximal placement correction (raw ≈86–100° az error →
oracle ≈0.4°) moves the mono/omni-downmix FAD objective by **≤0.11%** and leaves
per-clip embeddings essentially unchanged (cosine ≥ 0.9996). The headline is not an
AST artifact.

---

## Method (identical mono input to every backend)

* Mono input = the **omni / W channel** (unit-RMS via `rms_norm_by_w`) of each FOA
  render — exactly the input the AST diagnosis used and how FAD is computed in the
  V2SA literature (mono / omni downmix). Placement lives in the directional
  channels (Y, Z, X), which this input discards.
* Three FOA versions share the **same source content**, differ only in DoA:
  `raw` (model's own placement, ~86–100°) · `pred` (predicted re-steer, ~13°) ·
  `orac` (oracle re-steer, ~0.4°; GT-free "correct-DoA" reference).
* **50 segments** per generator model (ViSAGe + OmniAudio); **48** have real
  STARSS23 GT FOA on disk. (The AST diagnosis used a 10-clip omni subset — this run
  is a strictly larger, better-conditioned set.)
* Per-clip embedding = mean-pooled (AST/VGGish over frames) or clip-level
  (PANN 2048-D, CLAP 512-D). Set-level **FAD** = Fréchet distance over the per-clip
  embeddings (same formula as `embed_ast.frechet`).
* Backends: VGGish (torchvggish, 128-D), PANN CNN14-16k (`frechet-audio-distance`,
  2048-D), CLAP (laion-clap `630k-audioset`, 512-D, W resampled 16→48 kHz),
  AST (`MIT/ast-finetuned-audioset`, 768-D, re-run).

## Results

### ViSAGe generator

| embedding | dim | pair raw↔orac L2 (rel%) | cos(raw,orac) | FAD(raw,orac) | FAD raw→GT | FAD orac→GT | Δ (raw→orac) vs GT |
|---|---|---|---|---|---|---|---|
| VGGish | 128 | 0.0236 (0.94%) | 0.99992 | 0.00064 | 8.362 | 8.367 | +0.005 (**+0.06%**) |
| PANN   | 2048 | 0.0815 (0.74%) | 0.99994 | 0.0114 | 97.00 | 96.93 | −0.066 (**−0.07%**) |
| CLAP   | 512 | 0.0260 (2.60%) | 0.99956 | 0.00062 | 1.131 | 1.130 | −0.0012 (**−0.11%**) |
| AST    | 768 | 0.0662 (0.28%) | 0.99999 | 0.0083 | 128.54 | 128.52 | −0.016 (**−0.01%**) |

### OmniAudio generator

| embedding | dim | pair raw↔orac L2 (rel%) | cos(raw,orac) | FAD(raw,orac) | FAD raw→GT | FAD orac→GT | Δ (raw→orac) vs GT |
|---|---|---|---|---|---|---|---|
| VGGish | 128 | 0.0023 (0.09%) | 1.00000 | 3.5e-06 | 9.746 | 9.745 | −0.0002 (**−0.00%**) |
| PANN   | 2048 | 0.0059 (0.05%) | 1.00000 | 3.3e-05 | 97.37 | 97.37 | +0.0007 (**+0.00%**) |
| CLAP   | 512 | 0.0232 (2.32%) | 0.99969 | 0.00039 | 1.388 | 1.388 | −0.0006 (**−0.04%**) |
| AST    | 768 | 0.0073 (0.03%) | 1.00000 | 5.4e-05 | 130.94 | 130.93 | −0.002 (**−0.00%**) |

*Δ (raw→orac) vs GT* = how much fixing the placement moves the FAD-to-real-STARSS23-GT.
Across all 8 (model × embedding) cells it is **≤0.11% of the objective's own
magnitude** — a maximal placement correction is invisible to the standard mono-FAD
objective, on every embedding.

## Honest reading

1. **Not an AST artifact.** VGGish and CLAP — the two embeddings a reviewer actually
   expects FAD to use — behave identically to AST: FAD(raw,orac) ≈ 0 and the FAD-to-GT
   moves ≤0.11% when the 86° error is corrected. PANN agrees. Headline hardened.

2. **Not a tautology / dead metric.** Two built-in controls:
   * *The input is not identical.* The mono-W of `raw` vs `orac` differs by a real
     (if small) 0.02–0.05% mean relative-L2 — re-steer is a near-, not exact,
     W-preserving rotation. The ~0 FAD is a measurement, not `x−x`.
   * *The embeddings are alive.* FAD(raw, real-GT) is large on every backend
     (8.4 / 97 / 1.13 / 128), i.e. the embeddings easily separate our renders from
     real STARSS23 — yet register ~0 gap between an 86°-wrong and a correct placement
     of the *same* content. The metric can see content; it cannot see placement.

3. **Why it's structural.** The omni/W downmix that FAD consumes is (near-)invariant
   to soundfield rotation by construction; the entire 86° error lives in the
   directional channels the mono objective throws away. This is a property of *how
   FAD is applied* to spatial audio, independent of which AudioSet-family encoder
   supplies the embedding.

4. **The one nuance to report.** CLAP shows the largest per-clip embedding delta of
   the four (rel-L2 ~2.5% vs 0.3–0.9% for the others, cos 0.9996) — it is marginally
   more sensitive to the tiny W perturbation. Even so, its FAD-to-GT still moves only
   −0.11% / −0.04%, i.e. < 1/900 of the raw→GT gap. No embedding turns the placement
   error into a meaningful objective signal.

## Reproduce

```
multiFAD/.venv_fad/bin/python multiFAD/render_mono.py        # mono-W wavs (uses A_diagnosis/code/metrics.py)
multiFAD/.venv_fad/bin/python multiFAD/run_multifad.py       # vggish pann clap ast -> results_multifad.json
multiFAD/.venv_fad/bin/python multiFAD/gen_table.py          # -> summary_multifad.json + tables above
```

Env: fresh miniforge py3.12 venv at `multiFAD/.venv_fad`, torch 2.13.0+cu130
(CPU inference; driver too old for cu13 GPU — irrelevant for 5 s mono clips).
Full numbers in `results_multifad.json`; compact summary in `summary_multifad.json`.
All numbers are from real forward passes; none fabricated. Audio, venv, and model
caches are gitignored (heavy).
