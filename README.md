# vid2spat_2026 — Why Video-to-Spatial-Audio Generators Mis-Place Sound

Code, results and paper sources for

> **Seungryeol Paik**, *Why Video-to-Spatial-Audio Generators Mis-Place Sound: Optical-Mocap
> Evidence That the Training Objective Does Not Reward Placement*, submitted to ICASSP 2027.
> InnoCORE AI Meta-Scientist, KAIST / Department of Intelligence and Information, SNU.

Two released video-to-spatial-audio generators (ViSAGe, OmniAudio) are scored against measured
per-source optical-mocap direction of arrival from STARSS23. Both mis-place the source by 40–70°
and over-spin its motion; the failure is in the generated field, not the readout; the models' own
training objectives do not prefer correct placement; and re-encoding the generator's own content
along a visually predicted trajectory recovers placement without retraining.

## Layout

| directory | contents |
|---|---|
| `paper/` | `main.tex`, `results_table_compact.tex`, `refs.bib`, `spconf.sty`, `IEEEbib.bst`, `figures/`, `main.pdf`, `fidbuild.sh` (faithful page-count build with the real template font) |
| `inventory/` | the 156-window scope (15 moving / 141 static, 67 sources, 13 rooms) and the global sign convention |
| `results/main/` | Table 2: per-window and per-source AzMAE, seed checks, span-stratified control; `per_window_dirfix/` holds every per-window score file |
| `results/m1_objective/` | Mechanism 1: STFT/log-mel/FAD blindness, directional-vs-omni sensitivity, the models' own training objectives (`visage_dac_loss_dirfix.json`, `omniaudio_rf_loss_scaled.json`) and the random-rotation control (`visage_dac_loss_dirfix_randrot.json`) |
| `results/m2_conditioning/` | Mechanism 2: the inference-time conditioning sweep |
| `results/m3_attribution/`, `results/breadth/` | See2Sound, Sonic4D, LaSOT breadth and the uniform-map control |
| `results/decoder/` | the readout is not the error: DirAC diffuseness (`dirfix/`), PSELDnet on the 12-window subset (`dirfix/`) and on all 156 windows (`pseldnet_156/`), the elevation aggregate |
| `results/fix/` | the parameter method, the mocap-free equirect arm, the attribution decomposition and the permutation null |
| `results/attribution/` | every attribution arm, including the negatives |
| `results/toy_control/` | the loss × conditioning sufficiency grid |
| `results/movers_widened/` | the pre-registered mover widening (41 windows / 28 sources) |
| `results/listening_test/` | the pre-registered binaural listening test that failed its validity gate (pseudonymised responses, key, scoring) |
| `results/chance/` | the constant-azimuth reference |
| `results/pre_correction_direction_zero/` | **superseded** ViSAGe numbers scored with the camera-direction input left at "forward" (see below); kept for transparency, not cited |
| `code/` | decoder and scoring, re-steer, window selection, scale-up, the mocap-free arm, attribution arms, listening-test tooling, and `direction_fix/` (the corrected ViSAGe runner and the re-derivation scripts) |
| `provenance/` | the verdict file behind each result, including corrections and the negative pilots |

`MANIFEST.json` lists every file with a SHA-256 prefix and the claim it supports. Absolute run
paths are replaced by `<ROOT>`.

## The camera-direction correction (2026-09-08)

ViSAGe conditions on a camera-direction vector derived from its training crops. Our first runner
left it at "forward" while the evaluation crops were pointed at the source, so ViSAGe placed the
source near the crop centre and, scored in the world frame, read as 95° error. With the vector set
to the crop yaw (the window's mean mocap azimuth) the raw error is 46°; a post-hoc rotation of the
"forward" output by the same yaw gives the same 46°. Every ViSAGe-dependent number in the paper
comes from the corrected generation (`code/direction_fix/run_visage_foa_dir.py --dir-phi`).
OmniAudio has no direction input and is unaffected. Supplying the elevation component was piloted
and did not help (`provenance/RESULT.md`).

## Reproducing

1. Obtain STARSS23 (audio, video, metadata) from its own DOI; it is not redistributed here.
2. Install ViSAGe and OmniAudio from their official repositories; weights are not redistributed.
3. `code/decoder_and_scoring/` selects windows, renders crops, tracks with SAM2, generates,
   re-steers and scores (`run_segment.py`). Use `code/direction_fix/run_visage_foa_dir.py` in
   place of ViSAGe's demo runner so the camera-direction vector is set.
4. `code/scale/aggregate_c4.py` and `make_master_table.py` rebuild Table 2 from the per-window
   score files.
5. `bash paper/fidbuild.sh` reproduces the page count with the ICASSP template font.

## Not included

- STARSS23 media, generated FOA, frames, crops (corpus terms; reproducible from the code).
- Model weights (re-downloadable from the generators' repositories).
- A self-retracted MRSAudio lane (its released camera pose is nominal; the generator benchmark on
  it is not identifiable) and pre-rescale backups.

## Acknowledgement

This work was supported by the InnoCORE program of the Ministry of Science and ICT
(AI Meta-Scientist, N10260110).

## Citation

```bibtex
@inproceedings{paik2027vid2spat,
  author    = {Seungryeol Paik},
  title     = {Why Video-to-Spatial-Audio Generators Mis-Place Sound: Optical-Mocap Evidence That the Training Objective Does Not Reward Placement},
  booktitle = {submitted to IEEE ICASSP},
  year      = {2027}
}
```
