# E — Generated-FOA physical coherence (diffuseness / direct-energy)

**Date:** 2026-07-20  **Status:** DONE — **STRONG POSITIVE** (pre-empts the "your decoder is
wrong for THEIR FOA" reviewer escape, decisively).

## The objection this closes

A reviewer can grant our benchmark yet say: *"Your intensity-vector DoA decoder gives 74–100°
because it mis-reads a physically-valid FOA the generators produce — the field is fine, your
readout is wrong."* (A close cousin: *"maybe the generators emit diffuse / ambiguous fields that
no decoder can localize — so high error is expected, not a generator fault."*)

We answer with a **decoder-independent, channel-order-independent** physical measurement of the
field itself: DirAC **diffuseness** Ψ ∈ [0,1] (0 = coherent plane wave with one well-defined
instantaneous direction; 1 = fully diffuse, no net direction). Estimator = per short STFT frame,
expectation over the 150–6000 Hz band:
`Ψ(t) = 1 − ‖Σ_f Re(W*·[X,Y,Z])‖ / Σ_f ½(|W|²+|X|²+|Y|²+|Z|²)`, energy-weighted over active frames.
- **Permutation-invariant** over the 3 directional channels → sidesteps the OmniAudio ACN-vs-FuMa
  ordering ambiguity entirely (only needs W = channel 0). 
- **Per-frame (freq-averaged)** → a moving real source is NOT penalised (no time-averaging across
  the trajectory), so real STARSS23 is a fair reference.
- Estimator validated on synthetic fields: plane wave Ψ=0.000, fully-diffuse 4-ch white Ψ=0.970,
  50/50 mix Ψ=0.658. (`diffuseness.py` self-test.)

## Result (57 segments → 50 rendered; 4 conditions, same segments)

| condition            | Ψ mean | Ψ median | direct-energy % | movers Ψ | static Ψ |
|----------------------|:------:|:--------:|:---------------:|:--------:|:--------:|
| oracle re-steer      | **0.000** | 0.000 | **100%**        | 0.000    | 0.000    |
| OmniAudio (raw)      | 0.206  | 0.079    | 79.4%           | 0.345    | 0.157    |
| **ViSAGe (raw)**     | **0.454** | 0.467 | 54.6%           | 0.504    | 0.436    |
| **real STARSS23**    | **0.473** | 0.477 | 52.7%           | 0.578    | 0.438    |

(real n=48 — 2 clips' foa_dev audio not on disk locally; others n=50.)

> **⚠️ NORMALIZATION CORRECTION (2026-07-20, caught in adversarial DSP review).** The oracle floor
> was previously reported as **0.134** and mis-explained as an "encoder coherence ceiling." It was
> in fact a **normalization artefact**: the re-steer oracle encoder writes FuMa-W (1/√2) + **N3D**
> dipoles (√(3/2)·dir), a W:dipole gain ratio of 1:√3, which the SN3D-calibrated estimator reads as
> Ψ = 1 − √3/2 = **0.1340 exactly** for a *perfectly coherent* point source. Renormalising the
> oracle to true SN3D (W·√2, dipoles/√1.5) makes it read **Ψ = 0.0000** — the correct coherent
> floor (verified: the empirical oracle W²/dipole² ratio is **0.333** = 1:√3, N3D confirmed; the
> other three conditions are AmbiX SN3D, ratio >1). **Diffuseness is W-vs-dipole-gain-sensitive**
> (though permutation/sign invariant), so every condition must share one convention. The corrected
> oracle floor (0.000) only *strengthens* the story: a clean point encode is perfectly coherent,
> generators are not. The two load-bearing claims are normalization-safe: ViSAGe(SN3D)≈real(SN3D)
> and the within-ViSAGe corr(Ψ,AzMAE)=−0.597 (same convention throughout).

### Reading

1. **Generated FOA is physically coherent — NOT diffuse mush.** ViSAGe Ψ=0.454 is **statistically
   indistinguishable from real STARSS23 Ψ=0.473** (and matched per-kind: movers 0.50 vs 0.58,
   static 0.44 vs 0.44). OmniAudio Ψ=0.206 is **even MORE directional than real**. Both generators
   emit fields with a well-defined coherent instantaneous direction — the "diffuse/ambiguous field"
   escape is **false**.

2. **The SAME decoder reads coherent fields correctly.** On real STARSS23 it recovers mocap DoA at
   ~3.7° [V1b-setup/A1b]; on the oracle re-steer encode at ~0.3–0.4° [V1b]. Those fields are the
   same or LOWER coherence than the generated ones. So if a correct direction were present in the
   generated FOA, this decoder would read it. It reads 74–100° instead → the direction the
   generator encoded is coherent **but points the wrong way**. Failure is in **WHERE the source is
   aimed**, not in the readout.

3. **The nail — cleaner fields are MORE wrong.** Per-clip `corr(Ψ, AzMAE_hi) = −0.597` for ViSAGe:
   the *lower* the diffuseness (the *more* confidently directional the field), the *higher* the
   error. The most-coherent third (Ψ≈0.22) has AzMAE **150.5°** — the WORST. This is the exact
   opposite of the "decoder fails on ambiguous fields" prediction (which needs high-Ψ→high-error).
   The generator is **confident and wrong**, not uncertain. (OmniAudio per-clip AzMAE lives in V1c,
   not scored here; its aggregate Ψ<real already makes the point.)

**Net:** the generated Ambisonics is as physically coherent as a real room recording (ViSAGe) or
more so (OmniAudio); a decoder that recovers real/oracle direction to ≤4° reads it as 74–100° off;
and the cleanest generated fields are the most wrong. The decoder is exonerated on physical grounds
— **the generators encode a coherent source in the wrong direction.**

## Honest caveats

- OmniAudio Ψ is bimodal (median 0.079 ≪ mean 0.206, std 0.223): some clips extremely directional,
  some moderate. Even the moderate end is ≤ real. Report mean AND median.
- Ψ is band-limited (150–6000 Hz) to match the DoA decoder; a different band shifts absolutes but
  not the ordering (oracle < omni < visage ≈ real).
- oracle Ψ=0.000 after the SN3D renormalization above (was a 0.134 normalization artefact) — the
  coherent floor is a clean 0, exactly as a point-source encode should read.
- This measures the field's coherence, not its *correctness*; correctness is the DoA-vs-mocap error
  (the benchmark). The two together are the argument: coherent (here) + wrong (benchmark).

## Files
- `diffuseness.py` — estimator (+ synthetic self-test) & driver over the 50 segments × 4 conditions
- `make_fig.py` → `results/coherence.png` — (a) Ψ per condition, (b) Ψ-vs-AzMAE scatter
- `results/per_clip.json`, `results/aggregate.json`
