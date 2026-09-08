# Verification: vid2spatial ICASSP manuscript, direction-fixed lane (commit f06855e)

Read-only pass over paper/main.tex + paper/results_table_compact.tex against the *_dirfix sources.

## 1. Mismatches (2, one substantive)

**M1 (substantive, stale pre-correction number).** paper/main.tex:81
> "re-encoding the generator's own content along a predicted DoA cuts AzMAE $5$--$18\times$"

5-18x reconciles only with the PRE-correction ViSAGe raw values (90.7/15.6 and 95.7/5.4), as
planning/reviews_2026-09-08/A_spatial_audio.md:119 states explicitly. On the corrected
Table 1 the per-window raw/predicted ratios are 42.3/14.3 = 3.0, 46.0/5.4 = 8.5,
70.2/13.4 = 5.2, 61.4/5.4 = 11.4. Correct value: **$3$--$11\times$**, which is already what
main.tex:210 says. The intro and Section 5 currently disagree with each other.

**M2 (wording, contradicts new Mechanism 2).** paper/main.tex:78-79
> "(i) a diagnosis of why the failure survives training: the objective does not reward
> placement, absolute world azimuth is unreachable from the exposed conditioning, ..."

Mechanism 2 was rewritten to "the exposed conditioning grounds azimuth only partially"
(main.tex:188): the direction vector does carry world azimuth and halves the error
(95.2 -> 45.6 deg). "Unreachable" is the pre-correction claim. Suggested: "absolute world
azimuth is only partially reachable from the exposed conditioning".

## 2. Residue grep (0 hits)

No occurrences in main.tex or results_table_compact.tex of: "65--95", "95.7", "3.53", "182",
"cleanest ... most wrong", "coherent, not diffuse", "86 deg" correction, or any claim that
ViSAGe is worse than a constant azimuth. main.tex:137 correctly states ViSAGe clears the
79.4 deg constant bar and OmniAudio clears it on static only. The "95.2 deg" at main.tex:188
and the "95 deg" at main.tex:125 are the new zeroed-vector ablation, not residue.
The only story-level residue is M2 above.

## 3. Number-by-number verification (all confirmed unless noted)

Table 1 / results_table_compact.tex vs C4_scaleup_dirfix/results/aggregate_c4.json:
ViSAGe raw 42.32/45.98 per-window, 39.83/49.98 per-source; predicted 14.27/5.41, 14.35/6.26;
oracle 0.42/0.02, 0.43/0.02. OmniAudio raw 70.15/61.44, 67.49/65.14; predicted 13.37/5.38,
13.85/6.19; oracle 0.39/0.02. Footnote CIs [26.8,53.0]/[41.5,59.3] and [54.0,80.7]/[57.2,72.9]
all exact. 156 windows / 15 moving / 141 static / 67 sources / 13 rooms exact.

Paired counts (per_window_c4.json, recomputed): raw>predicted 149/156 ViSAGe, 154/156 OmniAudio;
raw>oracle 156/156 both. Span-compression >1 in 12/15 (ViSAGe) and 14/15 (OmniAudio).
Span-comp means 2.96 [1.98,4.03] and 5.96 [4.32,7.70]: exact.

Loss probe (C1_real_losses/visage_dac_loss_dirfix.json summary): n=156, n_oracle_lower=13 so
143/156 higher for the corrected variant; pct_mean 4.48 ("+4.5%"), CI [3.63,5.32] ("[+3.6,+5.3]");
sign-test p 7.5e-29 ("p<0.001"). Directional token disagreement 0.976/0.977/0.973 ("~98%"). All exact.

Diffuseness (E_coherence_dirfix): real 0.5059, ViSAGe 0.4937, OmniAudio 0.3019, n=156
("0.49 ~ real 0.51; OmniAudio 0.30"). Recomputed corr(Psi, ViSAGe AzMAE) = +0.411 ("+0.41");
lowest-coherence third Psi mean 0.273 ("~0.27") with AzMAE mean 26.58 ("26.6"), 26.6/3.7 = 7.2
("seven times"). All confirmed.

A-diagnosis (A_diagnosis_dirfix, recomputed over vs_gt, n=24 = 12 windows x 2 models):
raw DoA mean 56.20 -> oracle 0.29 ("56.2 -> 0.3"); full4_mrstft (orac-raw)/orac = 12.65% ("12.7%");
omni_mrstft and omni_logmel change by 0.005% and 0.010% ("0.0%, five significant figures");
dir3/omni mean-of-means 736.6/2668.7 ("737x / 2669x"), per-clip medians 937.2/2258.8
("937x/2259x"). All confirmed.

PSELDnet (C3_full_dirfix, azmae_hi): ViSAGe 39.70, OmniAudio best-hypothesis 57.70; the DSP
decoder on the same 12 tags gives 37.5 and 74.9 (per_window_c4.json). "39.7 vs 37.5, a 2.2 gap"
and "57.7 vs 74.9" exact.

Multi-seed (multiseed_visage_dirfix.json, 12 windows x 5 seeds): seed means
41.54/54.01/47.30/53.17/42.01 -> 47.61 +- 5.92 ("47.6 +- 5.9"); moving 48.23 / static 46.98
("48.2/47.0"). Exact.

41-mover widening (R2_movers/hi_metric_all_movers_dirfix.json): 41 windows / 28 sources /
12 rooms; raw 44.18/67.85, predicted 20.93/19.87, oracle 0.46/0.48 ("0.5"); raw>pred 31 and 37
of 41; constant-azimuth bar 78.75 ("78.8"). All exact. 41-15 = 26 added windows: consistent.

FAD (multiFAD_dirfix/summary_multifad.json): ViSAGe raw-vs-GT 4.92 / 59.20 / 0.71 / 93.10
("4.9/59/0.7/93"); largest |fad_movement_pct| across all 8 model x embedding cells is 0.462%
("<=0.5%"); n=312 = 156 x 2. Confirmed.

Figure 1 (paper/fig_killer_data.json): robust spans 141.3/48.4 = 2.92x and 191.0/48.4 = 3.95x
("2.9 / 3.9x"); GT endpoint excursion 54 deg matches the -120 -> -66 caption; re-steer AzMAE
9.4 deg matches "9 deg" (ledger section 5).

Mechanism 2 (planning/REVIEW_2026-09-08_cross.md:27-40): zeroed 95.2 deg with 81/156 windows
within +-20 deg; post-hoc rotation 45.9 deg; supplied direction vector 45.62 deg per-window all
("45.6"). All three exact.

## 4. Internal consistency

Consistent: abstract "40--70 deg" vs per-source 39.8-67.5 and body "per-window 42--70" vs
42.3-70.2; "three to six times" over-spin vs 2.96 and 5.96; abstract 17.1, 96%, 0.4 all match
Sections 5 and 6; "3--11x" (main.tex:210) matches Table 1; "~88% of the mean residual"
= (51.1-6.3)/51.1 = 87.7%; ">100x with an oracle" (45.6/0.06) holds.

Two soft points, neither an error of fact:

- **"two to four times the per-frame reverberation floor"** (abstract, and main.tex:125).
  Against the stated 15-20 deg floor the ratio range is 2.0x (40/20) to 4.7x (70/15).
  "2--4x" is right at the low-floor end but rounds 4.7 down to 4. Safest wording would be
  "two to five times", or keep 2--4x by quoting the floor as 20 deg in that sentence.
- **"$2.3$--$3.6\times$ above its own real-FOA floor"** (main.tex:158, OmniAudio under PSELDnet).
  Recomputed per kind: moving 63.65/29.24 = 2.18x, static 45.81/12.59 = 3.64x; pooled
  energy-weighted 58.93/25.76 = 2.29x. The upper bound 3.6 is exact; the lower bound is 2.2
  by the per-kind reading and 2.3 by the pooled-ew reading. Ambiguous, not wrong.
