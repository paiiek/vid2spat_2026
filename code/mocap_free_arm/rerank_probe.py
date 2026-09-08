"""E4-R --- Can a DEPLOYABLE re-ranker close the attribution gap the oracle bounds?

Context. The decomposition run (equirect_decomposition.json) showed the mocap-free equirect
readout is a RANKING failure, not a detection failure: a candidate box within 30 deg of the
true source is present in ~98% of frames, but the detector's top-1 is the best candidate in
only a small fraction of frames. Selecting per frame the candidate closest to the mocap
azimuth (an ORACLE over the detector's own candidate set) drops the error from 51.1 to 6.3 deg.

That oracle consumes mocap and is a ceiling. The open question the paper explicitly defers is
whether any signal available WITHOUT mocap recovers part of it. This probe answers it for the
cheap, deployable, purely-geometric family of rules -- rules that use only the candidate
azimuths already on disk, no mocap, no audio direction, no new model, no training:

  top1        the deployed baseline (detector's own ranking)          [reference]
  median      per-frame circular median of all candidates
  mode        the densest azimuth cluster over the whole segment (a persistent object)
  viterbi     dynamic program minimising frame-to-frame azimuth jumps (smoothest track)
  mode+vit    viterbi restricted to the densest cluster
  oracle      per-frame closest to mocap                              [ceiling]

Every rule is scored with the SAME longitude mapping, sign, threshold, fps and candidate sets
as the deployed run; only the selection rule changes. Circular statistics throughout.

NOTE ON THE BASELINE: the per-frame top-1 index was not persisted, so `top1` is taken from the
stored per-segment `azmae_realised` produced by the original run. All other rules are recomputed
here from `cand_az` / `gt_az`. The comparison is therefore rule-vs-rule on identical candidates.
"""
from __future__ import annotations
import os, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "equirect_decomposition.json")


def circ_diff(a, b):
    return (np.asarray(a) - np.asarray(b) + 180.0) % 360.0 - 180.0


def circ_median(a):
    """Angle minimising the sum of absolute circular deviations (grid search, 1 deg)."""
    a = np.asarray(a, dtype=float)
    if a.size == 0:
        return np.nan
    grid = np.arange(-180.0, 180.0, 1.0)
    cost = np.abs(circ_diff(a[None, :], grid[:, None])).sum(1)
    return float(grid[int(np.argmin(cost))])


def densest_cluster_centre(frames, half_width=20.0):
    """Centre of the azimuth window containing the most candidate detections over the segment."""
    allc = np.concatenate([np.asarray(f, dtype=float) for f in frames if len(f)])
    if allc.size == 0:
        return np.nan
    grid = np.arange(-180.0, 180.0, 1.0)
    counts = (np.abs(circ_diff(allc[None, :], grid[:, None])) <= half_width).sum(1)
    return float(grid[int(np.argmax(counts))])


def viterbi(frames, jump_penalty=1.0, restrict_to=None, half_width=40.0):
    """Pick one candidate per frame minimising sum |circ jump| * penalty.

    restrict_to: if given, only candidates within half_width of that azimuth are eligible
    (falls back to the full set on frames where that leaves nothing).
    Returns the selected azimuth per frame (nan where a frame had no candidate).
    """
    cs = []
    for f in frames:
        c = np.asarray(f, dtype=float)
        if restrict_to is not None and c.size:
            keep = np.abs(circ_diff(c, np.full_like(c, restrict_to))) <= half_width
            if keep.any():
                c = c[keep]
        cs.append(c)
    idx = [i for i, c in enumerate(cs) if c.size]
    if not idx:
        return np.full(len(frames), np.nan)

    cost = np.zeros(cs[idx[0]].size)
    back = []
    for k in range(1, len(idx)):
        prev, cur = cs[idx[k - 1]], cs[idx[k]]
        step = np.abs(circ_diff(cur[None, :], prev[:, None])) * jump_penalty  # (prev, cur)
        tot = cost[:, None] + step
        bi = np.argmin(tot, axis=0)
        back.append(bi)
        cost = tot[bi, np.arange(cur.size)]

    out = np.full(len(frames), np.nan)
    j = int(np.argmin(cost))
    out[idx[-1]] = cs[idx[-1]][j]
    for k in range(len(idx) - 1, 0, -1):
        j = int(back[k - 1][j])
        out[idx[k - 1]] = cs[idx[k - 1]][j]
    return out


def score(sel, gt):
    sel = np.asarray(sel, dtype=float)
    gt = np.asarray(gt, dtype=float)
    m = np.isfinite(sel)
    if not m.any():
        return float("nan")
    return float(np.mean(np.abs(circ_diff(sel[m], gt[m]))))


def run_rules(row):
    frames = [np.asarray(f, dtype=float) for f in row["cand_az"]]
    gt = np.asarray(row["gt_az"], dtype=float)
    centre = densest_cluster_centre(frames)
    out = {
        "median": score([circ_median(f) if len(f) else np.nan for f in frames], gt),
        "mode": score(np.full(len(frames), centre), gt),
        "viterbi": score(viterbi(frames), gt),
        "mode_vit": score(viterbi(frames, restrict_to=centre), gt),
        "oracle": row["azmae_oracle"],
        "top1": row["azmae_realised"],
    }
    return {k: (round(v, 2) if np.isfinite(v) else None) for k, v in out.items()}


def agg(rows, key):
    v = np.array([r[key] for r in rows if r[key] is not None], dtype=float)
    return dict(n=int(v.size), median=round(float(np.median(v)), 1),
                mean=round(float(v.mean()), 1))


def clip_agg(rows, tags, key):
    """Cluster-robust: mean within clip, then median/mean across clips."""
    import collections
    g = collections.defaultdict(list)
    for r, t in zip(rows, tags):
        if r[key] is not None:
            g[t].append(r[key])
    v = np.array([np.mean(x) for x in g.values()])
    return dict(n_clips=int(v.size), clip_median=round(float(np.median(v)), 1),
                clip_mean=round(float(v.mean()), 1))


def main():
    d = json.load(open(SRC))
    report = {"note": "deployable re-ranking rules over the SAME candidate sets; "
                      "no mocap, no audio direction, no training, no new model.",
              "sign": d["sign"], "thr": d["thr"], "fps": d["fps"]}
    RULES = ["top1", "median", "mode", "viterbi", "mode_vit", "oracle"]

    for name, key in [("nonspeech", "rows_nonspeech"), ("speech", "rows_speech")]:
        rows = [run_rules(r) for r in d[key]]
        tags = [r["clip"] for r in d[key]]
        report[name] = {rule: {**agg(rows, rule), **clip_agg(rows, tags, rule)}
                        for rule in RULES}
        report[name + "_per_segment"] = [
            {"tag": r["tag"], **s} for r, s in zip(d[key], rows)]

    allrows = [run_rules(r) for r in d["rows_nonspeech"] + d["rows_speech"]]
    alltags = [r["clip"] for r in d["rows_nonspeech"] + d["rows_speech"]]
    report["pooled"] = {rule: {**agg(allrows, rule), **clip_agg(allrows, alltags, rule)}
                        for rule in RULES}

    out = os.path.join(HERE, "rerank_probe.json")
    json.dump(report, open(out, "w"), indent=1)

    for name in ["nonspeech", "speech", "pooled"]:
        print(f"\n=== {name} ===")
        print(f"{'rule':10s} {'n':>3s} {'median':>7s} {'mean':>7s} {'clipmed':>8s} {'clipmean':>9s}")
        for rule in RULES:
            s = report[name][rule]
            print(f"{rule:10s} {s['n']:3d} {s['median']:7.1f} {s['mean']:7.1f} "
                  f"{s['clip_median']:8.1f} {s['clip_mean']:9.1f}")
    print("\nwrote", out)


if __name__ == "__main__":
    main()
