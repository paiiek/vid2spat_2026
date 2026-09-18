# Measuring Source Direction in Video-to-Spatial-Audio Generation

Code, results and paper sources for

> **Seungryeol Paik**, *Measuring Source Direction in Video-to-Spatial-Audio Generation with
> Optical-Mocap Ground Truth*, submitted to ICASSP 2027.
> InnoCORE AI Meta-Scientist, KAIST / Department of Intelligence and Information, SNU.
>
> 📄 [`paper/main.pdf`](paper/main.pdf) · 🧾 [`MANIFEST.json`](MANIFEST.json) (SHA-256 per file)

Two released video-to-spatial-audio generators, **ViSAGe** and **OmniAudio**, are scored against
measured per-source direction of arrival from the optical mocap of **STARSS23** — ground truth no
audio estimator produced. With every exposed input supplied, both put the sound **40–90° away from
where it is**, and neither tracks its motion.

---

## What the measurement says

|  | finding |
|---|---|
| 📐 **Placement** | 40–90° from the true azimuth, **2.0–5.9×** the 15–20° per-frame floor real recordings hit |
| 🔄 **Motion** | the decoded span stays near 132°/235° without tracking the source (ρ<sub>span</sub> = 0.25 / 0.10; real recordings reach 0.50) |
| 🎯 **Not the readout** | an independently trained localiser finds the same error in the generated field |
| 🧮 **Not the objective** | correcting placement lowers neither generator's own training loss; the exposed conditioning supplies at most a rotation |
| 🔧 **Fixable after the fact** | re-encoding each generator's own content along a trajectory recovers placement **without retraining** |

<p align="center">
  <img src="paper/figures/fig1_two_panel.png" width="720"
       alt="DoA over time, and decoded versus true azimuth span on the 41 mover windows"><br>
  <sub><b>Fig. 1 of the paper.</b> (a) DoA over time for one moving source: ground truth, raw
  generators and re-encoding. (b) Decoded vs true azimuth span on the 41 mover windows; dotted
  lines mark each series' median, labels give its &rho;<sub>span</sub>.</sub>
</p>

### AzMAE against mocap, degrees (paper Table 2)

| model | variant | main set, per window (mov. / stat.) | 41 movers (mean / median) | span ratio |
|---|---|---|---|---|
| **ViSAGe** <sub>AR codec</sub> | raw | 42.3 / 46.0 | 44.2 / 37.3 | 2.61 |
| | predicted | 14.3 / 5.4 | 20.9 / 13.8 | — |
| | detector-only | — | **28.5 / 10.7** | 1.45 |
| | oracle | 0.42 / 0.02 | 0.46 / 0.4 | — |
| **OmniAudio** <sub>flow matching</sub> | raw | 94.1 / 86.8 | 92.5 / 90.8 | 5.47 |
| | predicted | 13.4 / 5.4 | 19.9 / 14.1 | — |
| | detector-only | — | **27.2 / 11.3** | 1.45 |
| | oracle | 0.39 / 0.02 | 0.48 / 0.5 | — |
| *real FOA* | — | — | 37.2 / 34.8 | 3.45 |
| *best constant azimuth* | — | 66.6 / 79.4 | 78.8 | — |
| *uniform random* | — | 90.6 / 90.6 | 90.6 | — |

Detector-only is mocap-free (Grounding-DINO). It is **detector-dependent**: OWLv2 on the same
protocol gives 56.0 / 54.3, and the residual is largely visual attribution — the correct object is
among the candidates in 96 % of frames. The re-encoding is a bound, not a system.

Comparisons here are geometric. The pre-registered binaural listening test failed its validity gate
(static-head first-order rendering; listeners could not beat a constant answer on the real
recording), so no perceptual claim is made — the responses and scoring are in
`results/listening_test/` anyway.

---

## Repository layout

| directory | contents |
|---|---|
| `paper/` | `main.tex`, `results_table_compact.tex`, `refs.bib`, `spconf.sty`, `IEEEbib.bst`, `figures/`, `main.pdf`, `fidbuild.sh` (page-count build with the real template font) |
| `inventory/` | the 156-window scope (15 moving / 141 static, 67 sources, 13 rooms) and the global sign convention |
| `results/main/` | Table 2: per-window and per-source AzMAE, seed checks, span-stratified control; `per_window_dirfix/` holds every per-window score file |
| `results/m1_objective/` | Mechanism 1: STFT / log-mel / FAD blindness, directional-vs-omni sensitivity, the generators' own training objectives and the random-rotation control |
| `results/m2_conditioning/` | Mechanism 2: the inference-time conditioning sweep |
| `results/m3_attribution/`, `results/breadth/` | See2Sound, Sonic4D, LaSOT breadth and the uniform-map control |
| `results/decoder/` | the readout is not the error: DirAC diffuseness, PSELDnet on the 12-window subset and on all 156 windows, the elevation aggregate |
| `results/fix/` | the parameter method, the mocap-free equirect arm, the attribution decomposition and the permutation null |
| `results/attribution/` | every attribution arm, including the negatives |
| `results/toy_control/` | the loss × conditioning sufficiency grid |
| `results/movers_widened/` | the pre-registered mover widening (41 windows / 28 sources) |
| `results/listening_test/` | the listening test that failed its validity gate (pseudonymised responses, key, scoring) |
| `results/chance/` | the constant-azimuth reference |
| `results/pre_correction_direction_zero/` | **superseded** ViSAGe numbers (camera direction left at "forward"); kept for transparency, not cited |
| `code/` | decoder and scoring, re-steer, window selection, scale-up, the mocap-free arm, attribution arms, listening-test tooling, `direction_fix/` |
| `provenance/` | the verdict file behind each result, including corrections and the negative pilots |

`MANIFEST.json` lists every file with a SHA-256 prefix and the claim it supports. Absolute run
paths are replaced by `<ROOT>`.

---

## Reproducing

1. Obtain **STARSS23** (audio, video, metadata) from its own DOI; it is not redistributed here.
2. Install **ViSAGe** and **OmniAudio** from their official repositories; weights are not redistributed.
3. `code/decoder_and_scoring/run_segment.py` selects windows, renders crops, tracks with SAM2,
   generates, re-steers and scores. Use `code/direction_fix/run_visage_foa_dir.py` in place of
   ViSAGe's demo runner so the camera-direction vector is set.
4. `code/scale/aggregate_c4.py` and `make_master_table.py` rebuild Table 2 from the per-window
   score files.
5. `bash paper/fidbuild.sh` reproduces the page count with the ICASSP template font.

<details>
<summary><b>The camera-direction correction (2026-09-08)</b> — why some older numbers say 95°</summary>

ViSAGe conditions on a camera-direction vector derived from its training crops. Our first runner
left it at "forward" while the evaluation crops were pointed at the source, so ViSAGe placed the
source near the crop centre and, scored in the world frame, read as **95°** error. With the vector
set to the crop yaw (the window's mean mocap azimuth) the raw error is **46°**; a post-hoc rotation
of the "forward" output by the same yaw gives the same 46°. Every ViSAGe-dependent number in the
paper comes from the corrected generation
(`code/direction_fix/run_visage_foa_dir.py --dir-phi`). OmniAudio has no direction input and is
unaffected. Supplying the elevation component was piloted and did not help (`provenance/RESULT.md`).

</details>

<details>
<summary><b>Not included</b></summary>

- STARSS23 media, generated FOA, frames, crops (corpus terms; reproducible from the code).
- Model weights (re-downloadable from the generators' repositories).
- A self-retracted MRSAudio lane (its released camera pose is nominal, so the generator benchmark
  on it is not identifiable) and pre-rescale backups.

</details>

---

## Acknowledgement

This work was supported by the InnoCORE program of the Ministry of Science and ICT
(AI Meta-Scientist, N10260110).

## Citation

```bibtex
@inproceedings{paik2027vid2spat,
  author    = {Seungryeol Paik},
  title     = {Measuring Source Direction in Video-to-Spatial-Audio Generation with Optical-Mocap Ground Truth},
  booktitle = {submitted to IEEE ICASSP},
  year      = {2027}
}
```
