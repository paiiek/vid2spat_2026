# E5-B — active speaker detection does not recover the attribution gap either

**Date** 2026-08-07 · **Status** **NEGATIVE.** With E4-R, E4-AV and E5-A this is the **fourth**
measured family that fails to close the gap, and the first one aimed squarely at where the error is.

## Result — 8 speech movers, 25 fps, FACE candidate space, per-segment frame median

| rule | median | mean |
|---|--:|--:|
| top-1 (detector score) | **41.8** | 74.1 |
| **ASD (TalkNet)** | **63.0** | 80.2 |
| oracle (closest to mocap) | 3.8 | 5.5 |

**Win/loss vs top-1: 2 better, 5 worse, 1 tied.** The oracle at 3.8° confirms the correct face *is*
in the candidate set; ASD does not find it.

| segment | top-1 | ASD | oracle | med face px | track cover |
|---|--:|--:|--:|--:|--:|
| fold3_room6_mix003_2428 | 4.1 | 4.1 | 3.7 | 58 | 0.32 |
| fold3_room4_mix001_645 | 163.4 | 163.7 | 2.7 | 33 | 1.00 |
| fold4_room23_mix007_1022 | 7.9 | 7.9 | 1.4 | 77 | 0.57 |
| fold3_room6_mix004_995 | 161.5 | 161.5 | 12.0 | 194 | 1.00 |
| fold3_room21_mix017_147 | 75.8 | 75.9 | 10.2 | 67 | 1.00 |
| fold3_room4_mix001_540 | 166.7 | 166.9 | 3.8 | 33 | 1.00 |
| fold3_room6_mix006_295 | 6.0 | 11.8 | 3.4 | 83 | 0.39 |
| fold3_room6_mix006_450 | 7.2 | 50.1 | 6.6 | 55 | 0.54 |

## An implementation bug was found, fixed, and made the result *worse*

Worth recording because it is what separates a real negative from a broken integration.

The first run scored **41.9** — indistinguishable from top-1's 41.8 — which is exactly the pattern a
non-functional scorer produces. A diagnostic (`e5b_diag.py`) checked two things: whether TalkNet's
scores discriminate between tracks at all, and how often ASD simply re-picks top-1.

Scores did discriminate (spread 0.9–2.1 between tracks), but a real bug surfaced: **the face crop
geometry was wrong.** TalkNet does not consume the tight face box. `demoTalkNet.crop_video` takes a
2.8·bs window around the box centre, deliberately offset *downward* (y from centre−bs to
centre+1.8·bs) so the mouth and chin sit well inside, resizes to 224, and only then takes the centre
112. Feeding a tight box and centre-cropping keeps only the middle of the face and can cut the mouth
off entirely.

Fixed to reproduce their geometry exactly. **The corrected run is worse, not better** (41.9 → 63.0),
because the fix let ASD actually diverge from top-1 on two segments and it diverged *wrongly*
(6.0→11.8, 7.2→50.1). So the negative survives the fix — it is not the bug's shadow.

## What the diagnostic shows about *why*

- **ASD mostly re-picks the detector's own choice**: the selected track holds the same detection as
  top-1 on **74–93% of frames in 6 of 8 segments**. Where it agrees, nothing changes; where it
  disagrees, it is wrong.
- **TalkNet never confidently finds a speaker.** Every track in every segment scores a negative
  speaking logit (−3.3 to −1.2). The score is usable for *ranking* (it is a raw logit, so sign alone
  is not a verdict), but the demo treats 0 as the speaking threshold, and nothing here clears it.

## Honest scope — this is a bounded negative, and the bound is informative

The likeliest cause is one this paper has already documented in another guise: **domain shift**.
TalkNet is trained on AVA-ActiveSpeaker, i.e. *perspective* film footage with large frontal faces,
while ours are median **63 px** and **33 px** in the two worst segments.

> ### ⚠ Correction, 2026-08-07 (same day, after the fact)
>
> This section first attributed the domain shift to **equirect geometric distortion**, by analogy
> with the paper's Sonic4D result (~26.6° on an in-distribution crop vs ~80° on native 360). **That
> attribution is wrong, and measurement refuted it.**
>
> `e5c_distortion_probe.py` measured where these faces actually sit. They are essentially on the
> equator: pooled **|elevation| median 8.2°** (p90 23.2°, max 35.2°), so the equirect horizontal
> stretch 1/cos(el) is **1.01× median**, 1.09× at p90 and 1.22× at worst. There is almost no
> geometric distortion to correct.
>
> What survives of the domain-shift hypothesis is therefore **resolution and framing, not
> geometry**: small faces, at a distance, in rooms, often not facing the camera — none of which a
> re-projection fixes. The Sonic4D analogy still holds for *that* model on *whole-scene* grounding,
> where the crop also removes clutter and re-frames the subject; it does not transfer to the
> face-level claim made here.
>
> Consequence: a re-projected-crop variant (E5-C) is expected to change little. It is run anyway,
> with that expectation registered in advance.

Specific untested weaknesses, stated so nobody over-reads this:

- **One track is chosen per segment**, not per frame; a speaker change within 5 s cannot be tracked.
- Only 2–6 tracks survive the `MIN_TRACK=0.30` coverage filter, so the correct face may be discarded
  before scoring ever happens. The filter was fixed in advance and not tuned.
- No perspective **re-projection** of the equirect crop was attempted, which is the obvious remedy
  for the domain shift and is the natural next step if this arm is revisited.
- Face detection uses Grounding-DINO with a face prompt, not a dedicated face detector (S3FD) as
  TalkNet's own pipeline does.

## The pre-registered prediction held

`E5B_FEASIBILITY.md`, written before the run, predicted: *"Arm B should be expected to help least
exactly where the paper's error is worst."* It did. The two segments with 33 px faces —
`fold3_room4_mix001_645` and `_540` — are the same two where the detector loses the correct person
entirely, and ASD changes their 163°/167° errors by 0.3° and 0.2°.

## Consequence

Four families now measured and none recovers the gap: geometric rules, training-free synchrony, a
learned generic embedding, and a task-specific active speaker detector. The paper's claim does not
change shape — it was already "no rule we test recovers it" after E5-A — but the *bound* is now much
harder to dismiss, since the fourth attempt was the one purpose-built for the failure case.

What this does **not** license is "audio-visual correspondence cannot solve this". Every arm so far
has been off-the-shelf and perspective-trained, run on distorted 360 crops of small faces. The
untested lever is a model that either sees perspective re-projections or is trained on 360 content.
