# Listening aid — hear what the numbers describe

**This is not a listening test and not evidence.** No number in the paper may cite this directory.
The paper's position is unchanged: we report angular error, not listener judgements, and make no
perceptual claim about the corrected 14–17° residual.

## What this is

`render_binaural.py` renders four versions of three clips to headphone-ready stereo, so the author
can hear the difference the paper measures:

| version | what it is |
|---|---|
| `*.real.bin.wav` | the actual STARSS23 recording (the ground-truth field) |
| `*.raw.bin.wav` | the generator's own output |
| `*.predicted.bin.wav` | our re-steer along the vision-predicted trajectory |
| `*.oracle.bin.wav` | our re-steer along the mocap trajectory |

Clips: `fold4_room24_mix012_445` (the figure's clip, GT sweeps −120→−66°),
`fold3_room21_mix020_480`, `fold4_room23_mix011_452`.

Outputs land in `renders/` and are **not committed** — regenerate with
`<ROOT>/miniforge3/bin/python3 render_binaural.py` (needs the FOA outputs in the original
worktree, `<ROOT>/mmhoa/icassp2027/.../V1b_phase2/foa`).

## Method, stated because it is not evidence

FOA (AmbiX, ACN/SN3D) → 12 virtual loudspeakers on the horizontal circle by a basic first-order
decode → nearest-azimuth KEMAR HRIR → sum. Elevation is discarded, which costs nothing here (the
corpus's elevation range is ~0.5°).

## Direction sanity check (run before trusting your ears)

This project has been bitten by L/R inversions twice. On the figure's clip, whose GT is on the right
(−120→−66°, AmbiX +az = left), measured ILD (L−R) per second:

| version | 1 s | 2 s | 3 s | 4 s | 5 s |
|---|--:|--:|--:|--:|--:|
| real | −1.1 | −1.0 | −1.2 | −2.2 | −2.0 |
| oracle | −4.8 | −4.0 | −4.2 | −3.9 | −3.2 |
| raw | −0.7 | +0.2 | +0.9 | +0.4 | +0.5 |

Negative = right ear louder = correct side. `real` and `oracle` sit right as they should; `raw` has
no consistent side, which is the paper's "over-spins about a front-biased centre" in audible form.
