# E5-G vs E5-H — the paper's 4.5\deg rests on the configuration that tracks *worse*

**Date** 2026-08-14 · **Status** INTEGRITY FINDING, not a number error. Nothing published is wrong;
what is missing is that two runs of the same arm disagree on the segments the claim leans on, and
the paper quotes the older one.

## The disagreement

`E5EFGH_ATTRIBUTION_IS_SOLVABLE.md` presents the flagship wins from **E5-G** (`e5g_coverage.json`,
strict linking, `MIN_TRACK=0.05`), and the paper's 4.5\deg is the median of E5-G's `asd_covered`
column (2.4, 2.4, 3.0, 4.2, 4.7, 5.6, 7.9, 9.7 \Rightarrow **4.45**), against E5-G's oracle median 3.8.

**E5-H** (`e5h_gap_tracking.json`) then introduced gap-tolerant linking as a *fix* for the low
coverage. On the segments the write-up leads with, it does not reproduce them:

| segment | E5-G cover | E5-G ASD-on-covered | E5-H cover | E5-H ASD (segment) | top-1 |
|---|--:|--:|--:|--:|--:|
| `fold3_room4_mix001_645` | 0.10 | **3.0** | **1.00** | **163.6** | 163.4 |
| `fold3_room4_mix001_540` | 0.08 | **2.4** | 0.17 | 166.6 | 166.7 |
| `fold3_room6_mix004_995` | 0.20 | 7.9 | 0.11 | 161.5 | 161.5 |

Only `mix001_645` is a clean regression -- at coverage 1.00 there is no fallback left to blame, so
the track TalkNet ranked first is simply the wrong person, where the strict linker's short track was
right. The other two are coverage collapses in the opposite direction: gap-tolerant linking left
them at 0.11--0.17, so their segment medians are almost all top-1 fallback and E5-H never re-tests
what E5-G measured. **The mechanism, measured (E5-J, 2026-08-14) — and it is the opposite of what this file first
asserted.** The original text here claimed "a long wrong track outscores the short correct one; the
score is a mean over the track, so length buys confidence." That is **false**:
`corr(length, score) = −0.234` (strict) / **−0.322** (gap) over 79 / 64 scored tracks, and the
winning track is **never** longer than the most accurate one (0/8 in both linkers).

What actually happens is the reverse. The correct face is usually the *longest* track (127, 125,
105 frames), and TalkNet's mean-over-track score **penalises** length — a long track spans speech
*and* silence, so its mean is diluted, while a short fragment sitting on one burst scores high
regardless of whose face it is. On `fold4_room23_mix007_1022` the correct 127-frame track scores
−2.58 and ranks **last of nine**; the winner is a 20-frame fragment. Gap-tolerant linking makes this
worse precisely because it succeeds at its own job: it builds the long correct tracks that the
scorer then ranks lowest.

The remedy this implies (score per frame, or normalise by speaking-frame count, rather than mean
over the track) is **not** applied anywhere — doing so after seeing this would be exactly the
post-hoc tuning E5-I refuses. It is recorded as the diagnosis it is.

## Why this matters and what it does not change

- The paper's **conditional** claim — given a trackable face, ASD is near-oracle — is supported by
  E5-G and is not contradicted by E5-H, which never measures accuracy *on covered frames*. The two
  runs answer different questions and were read as if they answered the same one.
- The paper's **aggregate** claim — ASD does not help end-to-end — is supported by *both*.
- What is not defensible is presenting 4.5\deg without saying that it comes from the linker with
  ~10--24% coverage, and that the higher-coverage linker loses those very segments. A released
  artefact set makes both files public.

## Resolution taken

1. This file is the record; `E5EFGH_ATTRIBUTION_IS_SOLVABLE.md` now points at it.
2. E5-I runs **both** linkers and reports both, so the successor arm is never quoted from a single
   favourable configuration.
3. The paper's Limitations already calls 4.5\deg post-hoc and frame-selected by the model's own
   track. That sentence is the right place for the linker dependence, and it costs no page budget to
   say "on the short-track configuration" there — but only if E5-I does not replace the claim
   outright.
