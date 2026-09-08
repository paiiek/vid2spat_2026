# E5-K pre-registration — written and committed BEFORE the run

**Why this file exists.** E5-J found that TalkNet's track score *anti*-correlates with track length
(−0.234 / −0.322): the score is a mean over the track, so a long track spanning speech and silence
is diluted and a short fragment on one burst wins. The obvious remedy is to stop averaging. Adopting
it after seeing E5-J would be exactly the post-hoc tuning E5-I refuses — unless the prediction is
registered first and tested where it can fail. Hence this file, committed before the code runs.

## The change, and why it introduces no new hyperparameter

`e5b_asd_rerank.talknet_score` already computes block scores at context durations 1, 2 and 3 s and
returns their **mean**. E5-K returns their **maximum** instead: best evidence that this face speaks
at some point, rather than average evidence that it speaks throughout.

Nothing else changes. No threshold, no window length, no filter is added or swept. `AZ_GATE=30`,
`PATIENCE5=2`, `MIN_TRACK=0.05` stay exactly as in E5-I, and both face linkers are run.

## Registered predictions (falsifiable, and the primary one is on held-out data)

**P1 — PRIMARY, on the held-out non-speech movers (n=13).** These were never used to develop any
speech claim, and E5-I currently *loses* on them (top-1 10.0\deg \to E5-I 12.9\deg). If the
length-dilution diagnosis is right, max-scoring should stop that loss. **Success = non-speech median
within 1\deg of top-1's 10.0\deg (i.e. \le 11.0\deg). Failure = anything worse than E5-I's 12.9.**

**P2 — SECONDARY, speech (n=8).** Success = median better than E5-I's 12.4\deg under the strict
linker.

**P3 — ROBUSTNESS.** Under the gap-tolerant linker, where E5-I loses outright, max-scoring should
close at least half the gap to top-1. This is the linker whose long correct tracks E5-J showed are
ranked lowest, so it is where the mechanism predicts the largest effect.

## Stopping rule

**One run. No second configuration.** If P1 fails, E5-K is reported as a failed prediction and the
paper keeps E5-I's number and its "sensitive to which face track is trusted" caveat. If P1 passes
but P2 fails, E5-K is reported as a robustness result, not an improvement. Whatever happens, the
outcome is written into `E5K_VERDICT` and the paper is only touched if P1 **and** P2 both pass.

## What this can and cannot buy

Even if everything passes, this stays **post-hoc relative to the Arm B pre-registration** — the rule
was motivated by a diagnostic run on the same corpus. What the registration buys is that the
prediction was fixed in advance and tested first on data that could refute it. The paper must say so
in the same sentence if the number changes.
