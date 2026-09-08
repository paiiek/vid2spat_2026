# C5 — Elevation analysis (secondary axis)

**Question.** V1b Phase-2 / V1c scored only AZIMUTH. Do the FOA generators also place
ELEVATION wrong? If elevation error is clearly above the decoder's own floor, the claim
broadens from "don't encode azimuth" to "don't encode 3D direction". If it sits at/near the
floor (not resolvable / generators not clearly worse), we DROP elevation rather than over-claim.

**Method (reuse, no re-inference).** Decode el(t) directly from the on-disk generator FOA with
the IDENTICAL recipe used for azimuth (`V1b_phase2/scoring.doa_with_energy`: active-intensity,
fmin150/fmax6000, 0.10 s STFT, hi-energy = energy≥median). Compare to STARSS23 mocap **elevation**
GT (metadata col 4), hi-energy elMAE. Elevation has **no absolute-frame ambiguity** (unlike
azimuth's sign search) — up is up — so el is compared directly, no flip. Set = the SAME 50
windows scored for azimuth (sourced from the V1b seg JSONs; `selected_windows.json` had been
truncated to 12 by a later session and was NOT used).

**Floor.** Decoder-on-REAL-STARSS23-FOA hi-energy elMAE = **13.7° median / 16.3° mean** (V1b setup
verdict, n=16). A generator whose el error sits at that floor is indistinguishable from a perfect
elevation encoder.

## Results (hi-energy elMAE vs mocap, all 50 windows)

| model | elMAE median | elMAE mean | el bias (median) | vs 13.7° floor |
|---|---|---|---|---|
| **ViSAGe raw** | **20.1°** | **25.2°** | **+17°** (upward) | above (68% of windows above floor) |
| **OmniAudio raw** | 22.9°–103.6°† | 26.6°–92.3°† | +23°…+104° | above, but **confounded** (see †) |
| ViSAGe re-steer pred | 5.0° | 5.3° | −1.4° | below‡ |
| OmniAudio re-steer pred | 4.5° | 4.8° | −1.3° | below‡ |
| ViSAGe re-steer oracle | 0.0° | 0.1° | 0.0° | below‡ (synthetic) |
| OmniAudio re-steer oracle | 0.0° | 0.1° | 0.0° | below‡ (synthetic) |

Static subset (37 windows): ViSAGe raw 17.1° med, OmniAudio raw 100° med (wxyz-confounded),
re-steer pred 2.3° med. Moving subset (13 windows): ViSAGe raw 23.5°, re-steer pred 7.2°.

† **OmniAudio raw elevation is not interpretable.** `best_hyp` was chosen to minimise *azimuth*
error, which only constrains the X,Y channels — it does **not** pin the Z (height) channel. Decoding
OmniAudio el under the two plausible channel orders gives **22.9° (acn)** vs **103.6° (wxyz)** median
elMAE — an 80° swing purely from convention. The only robust statement: OmniAudio elevation is not
near the floor under *any* ordering, consistent with its already-catastrophic azimuth (placement-blind).

‡ **Re-steer numbers sit BELOW the 13.7° floor and are not comparable to it.** The floor was measured
on REAL recorded FOA (reverb + marker-vs-acoustic-center offset). Re-steer re-encodes a clean synthetic
point source at the predicted/oracle az/el, so decoding recovers it almost exactly. Re-steer pred ≈ 5°
therefore measures **how well the video (SAM2) vertical position predicts mocap elevation**, not an
acoustic floor. It still shows re-steer removes the raw upward bias (+17° → −1.4°).

## Reading it honestly

- **ViSAGe raw genuinely mis-places elevation, but the signal is MODEST and one-dimensional.** Median
  elMAE 20.1° (mean 25.2°) sits above the 13.7°/16.3° floor; 68% of windows exceed the median floor.
  The dominant effect is a **systematic +17° upward bias** — ViSAGe consistently renders sources
  *higher* than the mocap truth (fig. panel b: the cloud sits above y=x). This is above the floor but
  far less dramatic than azimuth (where raw ViSAGe is essentially decorrelated, r≈0, wrong span).

- **Elevation has almost no dynamic range in STARSS23** — median GT el-span per window ≈ 0.5° (37/50
  windows static in elevation; sources cluster near/below the horizon, −10° to −40°). So elevation is
  only testable as a **static placement offset**, NOT as a trajectory. El "tracking" correlation is
  largely undefined; the citable elevation result is the placement bias, not a motion metric.

- **OmniAudio elevation is confounded** by the Z-channel convention and should not be quoted as a clean
  failure magnitude.

- **Re-steer fixes elevation** (bias +17° → ≈0; oracle exact), consistent with the azimuth story — but
  via a synthetic encode, so it proves the fix removes the bias, not that it beats an acoustic floor.

## Verdict

**Elevation is a WEAK, secondary axis — a soft yes, not a headline.** It broadens the claim modestly
and only for ViSAGe: raw ViSAGe places sources with a **systematic +17° upward bias (elMAE 20° vs the
13.7° decoder floor, 2/3 of windows above floor)**, so the generator mis-encodes *height* as well as
azimuth — supporting "don't trust the generator's 3D direction". But three caveats keep it off the
headline: (1) OmniAudio's el is convention-confounded (22.9°–103.6°) and uninterpretable; (2) STARSS23
elevation barely moves (GT span ≈0.5°), so only static placement — not trajectory — is testable;
(3) re-steer's sub-floor el numbers are synthetic-encode artifacts, not an acoustic comparison.

**Recommendation:** keep AZIMUTH as the headline. Report elevation as a **single supporting sentence**
— "the same generators also mis-place elevation: raw ViSAGe shows a systematic +17° upward bias
(elMAE 20° vs a 13.7° decoder floor)" — and explicitly cite it as a *placement-offset* result on
static sources, not a tracking result. Do NOT report OmniAudio elevation numbers as a magnitude.

**Biggest caveat:** elevation GT in STARSS23 has near-zero dynamic range and a marker-height-vs-
acoustic-center offset that already costs the decoder 13.7°; ViSAGe's 20° sits only ~6° above that
floor. The result is real (systematic bias, majority of windows) but thin — over-reading elevation
magnitude, or reporting OmniAudio's convention-driven el, would be over-claiming.

## Files
- `decode_elevation.py` — el decode + aggregate (recipe parity with V1b `scoring.py`)
- `make_fig.py`, `figs/c5_elevation.png` — (a) per-model elMAE vs floor, (b) ViSAGe decoded-vs-true el scatter
- `results/aggregate.json`, `results/el_*.json`, `results/all_segments.json`
