"""E4-AV --- a DEPLOYABLE audio-visual-synchrony re-ranker for the attribution bottleneck.

WHY THIS EXISTS
---------------
The decomposition showed the mocap-free equirect readout fails by RANKING: the correct box is in
the detector's candidate list in ~96% of frames, and an oracle over the detector's own candidates
drops the error 51.1 -> 6.3 deg mean. The geometric-rule probe (`rerank_probe.py`) then showed
that NO mocap-free geometric rule recovers any of that gap -- median/mode/Viterbi are all 20-45
deg WORSE than the detector's top-1, because the candidate set is dominated by objects that are
stationary, persistent and smooth. The conclusion was that the residual needs a signal that knows
which object is SOUNDING.

This script supplies exactly such a signal, without any new model:

    a sounding object's VISUAL MOTION is temporally correlated with the AUDIO ENVELOPE.

Footsteps, vacuum cleaners, a played instrument, a talking person -- all modulate pixels in step
with the sound. A wall, a sofa or a silent bystander does not.

NON-CIRCULARITY (the discipline this whole line of work lives by)
  * Uses audio CONTENT/TIMING only -- the broadband envelope of the W (omni) channel. It never
    touches audio DIRECTION, which is the quantity being predicted. Feeding a DoA estimate back
    in would be circular; an envelope cannot be, because it is direction-free by construction.
  * No mocap anywhere: no seed, no crop pointing, no per-scene calibration.
  * Same detector, same threshold (0.20), same fps (5), same prompts, and the SAME global sign
    convention taken from `equirect_param.json` -- NOT re-fit here.
  * No training, no learned parameters. The one design constant (the linking IoU/centre gate) is
    set once below and applied to every segment and class.

METHOD
  1. Detect candidates per frame (Grounding-DINO, unchanged).
  2. Link detections across frames into short tracks by nearest centre with a gate, so a
     candidate has a time course. (Equirect wrap handled on the x axis.)
  3. Visual motion feature per track per frame: mean absolute grayscale frame difference inside
     the box, normalised by box area -- how much that object's pixels are changing.
  4. Audio envelope: short-time RMS of the real recorded W channel over the same window,
     resampled to the frame grid, both series mean-removed.
  5. Track score = Pearson correlation(motion, envelope). Pick the highest-scoring track and read
     its per-frame longitude through the SAME fixed pixel->azimuth map.
  6. Frames where the chosen track is absent fall back to the detector's top-1 (so the method can
     only differ from the baseline where it actually has an opinion).

REPORTED AGAINST: top-1 (the deployed baseline) and the mocap oracle (the ceiling). We report
per-window and clip-clustered median/mean, on the same movers, with no re-grouping.

PRE-REGISTERED EXPECTATION (recorded before running): this should help most on footsteps and
domestic appliances (strong, periodic motion-sound coupling) and least on speech, where the
visual motion is a small mouth/face region inside a large person box and the box's aggregate
motion is dominated by body sway that is NOT locked to the speech envelope. If it helps
everywhere equally we should be suspicious; if it helps nowhere, the AV-correspondence lever is
weaker than the oracle gap suggests and we report that.
"""
from __future__ import annotations
import os, sys, json, glob, subprocess, collections
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "V1b_phase2"))
sys.path.insert(0, os.path.join(HERE, "..", "E2_detector_seeded"))
import pick_windows as PW                     # noqa: E402
import run_det_seeded as DET                  # noqa: E402
from scoring import load_gt_window            # noqa: E402

sys.path.insert(0, HERE)
from equirect_param_doa_all import (          # noqa: E402  reuse EXACT run definitions
    CLASS_PROMPT, GROUP, SIGN, THR, FPS, VIDEO, build_movers, frames_for, az_from_cx, circ,
)

FOA_DIR = "<ROOT>/mmhoa/data/starss23/foa_dev"
OUT_JSON = os.path.join(HERE, "av_sync_rerank.json")

LINK_GATE = 0.12      # max normalised centre distance to continue a track (one constant, fixed)
MIN_TRACK = 0.6       # a track must cover >=60% of frames to be eligible


def load_gray(fdir):
    from PIL import Image
    fs = sorted(glob.glob(os.path.join(fdir, "*.jpg")))
    ims = [np.asarray(Image.open(f).convert("L"), dtype=np.float32) / 255.0 for f in fs]
    return ims


def audio_envelope(clip, split, t0, t1, n_frames):
    """Short-time RMS of the real recorded W channel, on the frame grid. Direction-free."""
    import soundfile as sf
    p = os.path.join(FOA_DIR, split, clip + ".wav")
    info = sf.info(p)
    sr = info.samplerate
    a, _ = sf.read(p, start=int(t0 * sr), stop=int(t1 * sr), always_2d=True)
    w = a[:, 0].astype(np.float64)                      # W = omni, carries no direction
    edges = np.linspace(0, len(w), n_frames + 1).astype(int)
    env = np.array([np.sqrt(np.mean(w[a_:b_] ** 2) + 1e-20) for a_, b_ in zip(edges[:-1], edges[1:])])
    return env


def link_tracks(per_frame):
    """per_frame: list over frames of [(cx,cy,box)]. Nearest-centre linking with a gate."""
    tracks = []          # each: dict(frames={fi: (cx,cy,box)}, last=(cx,cy), alive=bool)
    for fi, dets in enumerate(per_frame):
        used = set()
        for tr in tracks:
            if not tr["alive"]:
                continue
            best, bd = None, 1e9
            for j, (cx, cy, box) in enumerate(dets):
                if j in used:
                    continue
                dx = abs(cx - tr["last"][0]); dx = min(dx, 1.0 - dx)      # equirect wrap
                d = float(np.hypot(dx, cy - tr["last"][1]))
                if d < bd:
                    bd, best = d, j
            if best is not None and bd <= LINK_GATE:
                cx, cy, box = dets[best]
                tr["frames"][fi] = (cx, cy, box); tr["last"] = (cx, cy); used.add(best)
            else:
                tr["alive"] = False
        for j, (cx, cy, box) in enumerate(dets):
            if j not in used:
                tracks.append(dict(frames={fi: (cx, cy, box)}, last=(cx, cy), alive=True))
    return tracks


def box_motion(ims, box, size):
    """Mean |frame difference| inside the box, per frame (0 at the first frame)."""
    W, H = size
    x0, y0, x1, y1 = box
    c0, c1 = int(max(0, min(x0, x1))), int(min(W, max(x0, x1)))
    r0, r1 = int(max(0, min(y0, y1))), int(min(H, max(y0, y1)))
    if c1 - c0 < 2 or r1 - r0 < 2:
        return None
    vals = [0.0]
    for k in range(1, len(ims)):
        d = np.abs(ims[k][r0:r1, c0:c1] - ims[k - 1][r0:r1, c0:c1])
        vals.append(float(d.mean()))
    return np.array(vals)


def corr(a, b):
    if len(a) < 4 or np.std(a) < 1e-9 or np.std(b) < 1e-9:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def run_segment(s):
    fdir = frames_for(s)
    files = sorted(glob.glob(os.path.join(fdir, "*.jpg")))
    if len(files) < 5:
        return None
    ims = load_gray(fdir)
    n = len(files)
    prompt = CLASS_PROMPT[s["cls"]]

    per_frame, size = [], None
    for f in files:
        dets, size = DET.detect(f, prompt, thr=THR)
        per_frame.append([(0.5 * (d["box"][0] + d["box"][2]) / size[0],
                           0.5 * (d["box"][1] + d["box"][3]) / size[1],
                           d["box"]) for d in dets])
    if not any(per_frame):
        return None

    # --- GT on the frame grid
    f0, f1 = s["win_f"]
    gt_az, _ = load_gt_window(s["clip"], s["split"], f0, f1)
    ft = np.arange(n) / FPS
    gi = np.clip(np.round(ft / PW.FRAME_S).astype(int), 0, len(gt_az) - 1)
    g = np.asarray(gt_az)[gi]

    # --- baseline: detector top-1 (first det = highest score, as in the deployed run)
    top_az = np.array([az_from_cx(d[0][0]) if d else np.nan for d in per_frame])

    # --- oracle over the candidate set (ceiling)
    orc_az = np.array([
        (lambda c: c[int(np.argmin(np.abs(circ(c, np.full_like(c, g[i])))))])(
            np.array([az_from_cx(x[0]) for x in d])) if d else np.nan
        for i, d in enumerate(per_frame)])

    # --- AV-synchrony re-rank
    env = audio_envelope(s["clip"], s["split"], s["win_t"][0], s["win_t"][1], n)
    env = env - env.mean()
    best_tr, best_sc = None, -2.0
    for tr in link_tracks(per_frame):
        if len(tr["frames"]) < MIN_TRACK * n:
            continue
        idx = sorted(tr["frames"])
        boxes = np.array([tr["frames"][i][2] for i in idx], dtype=float)
        mot = box_motion(ims, boxes.mean(0), size)
        if mot is None:
            continue
        sc = corr(mot[idx], env[idx])
        if sc > best_sc:
            best_sc, best_tr = sc, tr
    av_az = top_az.copy()
    if best_tr is not None:
        for i, (cx, cy, box) in best_tr["frames"].items():
            av_az[i] = az_from_cx(cx)

    def sc(a):
        m = np.isfinite(a)
        return float(np.mean(np.abs(circ(a[m], g[m])))) if m.any() else float("nan")

    return dict(tag=s["tag"], clip=s["clip"], cls=s["cls"], group=s["group"],
                source_id=s["source_id"], n_frames=n,
                av_corr=round(best_sc, 3) if best_tr is not None else None,
                top1=round(sc(top_az), 2), av=round(sc(av_az), 2), oracle=round(sc(orc_az), 2))


def summarize(rows):
    def agg(v):
        v = np.asarray(v, float)
        return dict(n=int(v.size), median=round(float(np.median(v)), 1),
                    mean=round(float(v.mean()), 1))

    def clus(rr, field):
        d = collections.defaultdict(list)
        for r in rr:
            d[r["clip"]].append(r[field])
        v = np.array([np.mean(x) for x in d.values()])
        return dict(n_clips=int(v.size), clip_median=round(float(np.median(v)), 1),
                    clip_mean=round(float(v.mean()), 1))

    out = {}
    groups = {"pooled": rows}
    for gname in sorted({r["group"] for r in rows}):
        groups[gname] = [r for r in rows if r["group"] == gname]
    for gname, rr in groups.items():
        out[gname] = {f: {**agg([r[f] for r in rr]), **clus(rr, f)}
                      for f in ["top1", "av", "oracle"]}
    return out


def main():
    movers = build_movers()
    rows = []
    for i, s in enumerate(movers):
        try:
            r = run_segment(s)
        except Exception as e:  # noqa: BLE001
            print(f"  FAIL {s['tag']}: {repr(e)[:120]}"); continue
        if r is None:
            print(f"  SKIP {s['tag']} (no detections)"); continue
        rows.append(r)
        print(f"[{i+1}/{len(movers)}] {r['tag']:34s} {r['cls']:10s} "
              f"top1 {r['top1']:6.1f}  AV {r['av']:6.1f}  oracle {r['oracle']:6.1f}  "
              f"(corr {r['av_corr']})")
    summ = summarize(rows)
    json.dump(dict(rows=rows, summary=summ, link_gate=LINK_GATE, min_track=MIN_TRACK,
                   sign=SIGN, thr=THR, fps=FPS), open(OUT_JSON, "w"), indent=1)
    print("\n=== AV-synchrony re-rank ===")
    for gname, d in summ.items():
        print(f"{gname:10s} n{d['top1']['n']:3d} | top1 {d['top1']['median']:6.1f}/"
              f"{d['top1']['mean']:6.1f} | AV {d['av']['median']:6.1f}/{d['av']['mean']:6.1f} | "
              f"oracle {d['oracle']['median']:6.1f}/{d['oracle']['mean']:6.1f}   (median/mean)")
    print("wrote", OUT_JSON)


if __name__ == "__main__":
    main()
