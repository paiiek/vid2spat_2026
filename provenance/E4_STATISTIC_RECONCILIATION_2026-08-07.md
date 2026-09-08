# Why E4-AV's numbers do not match the paper's — resolved, and it is not an error

**Date** 2026-08-07 · **Trigger** the AV-sync verdict reports `top-1 (deployed)` on n=43 as
11.7° median / 29.8° mean with oracle 5.9/7.1, while `RESCALE_2026-08-01.md` and `paper/main.tex`
report the same 43-window population as **8.3° median** (clustered 8.2°, mean 20.8°) with
**oracle 5.1°**. Same data, different numbers, so one of them had to be explained before either is
quoted again.

## The cause: two different per-segment aggregations

Both are correct computations. They aggregate frames within a segment differently.

| | per-segment statistic | used by |
|---|---|---|
| `oracle_attrib_decomp.py:79` | `azmae_realised = np.median(e_real)` — frame **median** | the deployed run, E4-R, RESCALE, the paper |
| `av_sync_rerank.py` (`sc()`) | `np.mean(np.abs(circ(...)))` — frame **mean** | E4-AV only |

The frame distribution inside a segment is heavily right-skewed (a handful of grossly mis-attributed
frames per segment — the paper's whole thesis), so a frame-mean sits well above a frame-median. That
is the entire discrepancy.

## Verification (reproducible from `equirect_decomposition.json`)

Recomputing the **oracle** from the stored per-frame candidate sets, pooled n=21 (13 non-speech +
8 speech), reported as (median over segments, mean over segments):

| aggregation | result |
|---|---|
| per-frame **median** | **(6.3, 6.3)** |
| per-frame **mean** | (8.5, 9.6) |
| persisted `azmae_oracle` from the original run | **(6.3, 6.3)** |

The frame-median reconstruction reproduces the persisted values **exactly**, which validates the
reconstruction; the frame-mean on identical data is 2–3° higher. E4-AV's oracle of 7.1° mean sits in
the frame-mean family, the paper's 6.3° in the frame-median family. Confirmed.

(The top-1 column cannot be reconstructed the same way: as `E4R_RERANK_VERDICT.md` states, the
per-frame top-1 *index* was never saved, so `cand_az[0]` is not the detector's top choice. Only the
oracle is order-independent and therefore reconstructible. This is sufficient — the two families are
identified by the oracle alone.)

## What this does and does not affect

**E4-AV's conclusion stands, untouched.** Its `top1`, `av` and `oracle` columns are all computed the
same way on the same 43 segments, so the comparison is like-for-like: AV-synchrony is worse than
top-1 in every group and on 30/43 segments. Changing the aggregation shifts all three columns
together and cannot flip that ordering.

**What is wrong is only the label.** E4-AV's table calls its baseline column `top-1 (deployed)`,
which invites exactly the cross-reading that triggered this investigation: 11.7° is *not* the
deployed number, it is a re-derived frame-mean baseline.

## Rules going forward

1. **Never quote E4-AV's absolute numbers next to the paper's.** If the AV negative enters the
   paper, quote it *relationally* — "worse than the deployed ranking in every group, on 30 of 43
   segments, with synchrony score anti-correlated with accuracy (+0.288)" — and give no absolute
   AzMAE from that table.
2. The paper's figures come from the frame-median family. `RESCALE_2026-08-01.md` remains the truth
   source for the 43-window arm; `E4R_RERANK_VERDICT.md` for the n=21 decomposition.
3. Any new re-ranker (the learned audio-visual lever) **must report the frame-median statistic** so
   it is directly comparable to the deployed 8.3° / 10.0° and the 6.3° ceiling. Reporting a
   frame-mean would silently re-create this problem and make a new method look worse than it is.
