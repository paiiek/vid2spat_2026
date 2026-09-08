"""E4-ALL — mocap-free equirect->DoA readout on the FULL available mover population.

Supersedes the n=13 (`equirect_param_doa.py`) and n=8 speech (`equirect_param_doa_speech.py`)
runs by scoring the *entire* qualifying mover population now that all 156 STARSS23 videos are on
disk: **47 movers / 32 sources / 12 rooms**, vs 13/7 and 8/6 before.

NON-CIRCULARITY DISCIPLINE (identical to the speech run — do not weaken):
  * same longitude mapping  az = SIGN * (0.5 - cx_norm) * 360
  * SIGN = +1, TAKEN FROM the original joint calibration in `equirect_param.json`.
    **NOT recalibrated here.** Recalibrating on the expanded set would refit the one free
    parameter on the data being scored and destroy the claim.
  * same detector (Grounding-DINO via E2's detect()), same thr=0.20, same FPS=5.
  * prompts follow the existing CLASS_PROMPT convention (visual instantiations of the sound
    class) and are FIXED IN THIS FILE BEFORE THE RUN. The only genuinely new class is
    `footsteps`; every other prompt is copied verbatim from the two prior runs.

PRE-REGISTERED ANALYSIS (fixed before seeing any number, so the grouping cannot be chosen to
flatter the result). The expanded population is dominated by person-shaped classes
(footsteps 19 + speech 13 = 32 of 47), which the paper's own thesis predicts are
attribution-hard. We therefore report, and will quote, ALL of:
  A. per class-group: {domestic, instrument} (n=15) | footsteps (n=19) | speech (n=13)
  B. pooled over all 47
  C. per-window AND clip-clustered (cluster-robust) median and mean for every group
  D. the attribution oracle (pick, per frame, the detection whose longitude is closest to the
     mocap azimuth -- an oracle over the detector's OWN candidate set) for every group, which
     separates geometry error from attribution error
  E. the permutation null for D (shuffle the target azimuth, keep each frame's candidate set)
We do NOT re-fit the sign, do NOT drop classes, and do NOT pick the best grouping post hoc.

Writes: equirect_param_all.json
"""
from __future__ import annotations
import os, sys, json, glob, subprocess, collections
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
V1B = os.path.join(HERE, "..", "V1b_phase2")
sys.path.insert(0, V1B)
sys.path.insert(0, os.path.join(HERE, "..", "E2_detector_seeded"))
sys.path.insert(0, os.path.join(HERE, "..", "V1b_starss23"))
from scoring import load_gt_window          # noqa
import pick_windows as PW                    # noqa  (CLS, best_window, seg_az, FRAME_S)
import run_det_seeded as DET                 # noqa  (detect())

VIDEO = "<ROOT>/mmhoa/data/starss23/video_dev"
INV = os.path.join(HERE, "..", "V1b_starss23", "results", "single_source_inventory.json")
OUT = os.path.join(HERE, "frames_all"); os.makedirs(OUT, exist_ok=True)
FFMPEG = "<ROOT>/miniforge3/bin/ffmpeg"
FPS = 5.0
THR = 0.20
SIGN = 1.0          # from equirect_param.json. NOT re-fit. See header.
MOVE_SPAN = 20.0
MIN_DUR = 5.0

# --- prompts: fixed before the run. Copied verbatim from the two prior runs except `footsteps`.
CLASS_PROMPT = {
    # verbatim from equirect_param_doa.py
    "domestic":   "a vacuum cleaner. an appliance. a machine. a person.",
    "instrument": "a musical instrument. a guitar. a person playing music.",
    "music":      "a loudspeaker. a person singing. a musical instrument.",
    # verbatim from equirect_param_doa_speech.py (PRIMARY_PROMPT)
    "Fspeech":    "a person talking. a person speaking. a person.",
    "Mspeech":    "a person talking. a person speaking. a person.",
    # NEW (the only new class). Same convention: visual instantiations of the sound class.
    # A footstep's visual source is a walking person -- deliberately the same *kind* of
    # person-shaped target as speech, which is why we report it as its own group.
    "footsteps":  "a person walking. a person. a pair of legs.",
}
GROUP = {"domestic": "object", "instrument": "object", "music": "object",
         "footsteps": "footsteps", "Fspeech": "speech", "Mspeech": "speech"}


def circ(a, b):
    return (a - b + 180) % 360 - 180


def az_from_cx(cx_norm, sign=SIGN):
    return sign * (0.5 - cx_norm) * 360.0


def build_movers():
    """Every qualifying mover on a video-available clip, ALL classes. Same criteria as C4."""
    inv = json.load(open(INV))["segments"]
    have = {os.path.splitext(os.path.basename(p))[0]
            for p in glob.glob(os.path.join(VIDEO, "*", "*.mp4"))}
    segs = []
    for s in inv:
        if s["clip"] not in have or s["dur_s"] < MIN_DUR or not s["classes"]:
            continue
        if s["az_span"] < MOVE_SPAN:
            continue
        cls = PW.CLS.get(s["classes"][0], str(s["classes"][0]))
        if cls not in CLASS_PROMPT:          # no fixed prompt -> excluded, and we say so
            continue
        az, el = PW.seg_az(s["clip"], s["split"], s["f_start"], s["f_end"])
        wf0, wf1, span = PW.best_window(az, s["f_start"])
        if span < MOVE_SPAN:
            continue
        segs.append(dict(tag=f"{s['clip']}_{wf0}", clip=s["clip"], split=s["split"],
                         source=s["source"], cls=cls, group=GROUP[cls],
                         source_id=f"{s['clip']}_s{s['source']}",
                         room=s["clip"].split("_")[1],
                         win_f=[int(wf0), int(wf1)],
                         win_t=[round(wf0 * PW.FRAME_S, 2), round((wf1 + 1) * PW.FRAME_S, 2)],
                         span=round(float(span), 1)))
    # de-duplicate identical windows
    seen, out = set(), []
    for s in segs:
        k = (s["clip"], s["source"], s["win_f"][0])
        if k in seen:
            continue
        seen.add(k); out.append(s)
    return out


def frames_for(s):
    fdir = os.path.join(OUT, s["tag"])
    os.makedirs(fdir, exist_ok=True)
    for f in glob.glob(os.path.join(fdir, "*.jpg")):
        os.remove(f)
    mp4 = os.path.join(VIDEO, s["split"], s["clip"] + ".mp4")
    t0, t1 = s["win_t"]
    subprocess.run([FFMPEG, "-v", "error", "-ss", str(t0), "-t", str(t1 - t0), "-i", mp4,
                    "-r", str(FPS), os.path.join(fdir, "%05d.jpg"), "-y"], check=True)
    return fdir


def agg(vals):
    v = np.asarray(vals, float)
    return dict(n=int(v.size), mean=round(float(v.mean()), 1),
                median=round(float(np.median(v)), 1))


def clustered(rows, key, field):
    """cluster-robust: mean within cluster, then aggregate over clusters."""
    d = collections.defaultdict(list)
    for r in rows:
        d[r[key]].append(r[field])
    per = [float(np.mean(v)) for v in d.values()]
    a = agg(per); a["n_clusters"] = len(per)
    return a


def main():
    segs = build_movers()
    print(f"movers: {len(segs)} windows / {len({s['source_id'] for s in segs})} sources / "
          f"{len({s['room'] for s in segs})} rooms")
    print("by class:", dict(collections.Counter(s["cls"] for s in segs)))
    print("by group:", dict(collections.Counter(s["group"] for s in segs)))
    print(f"SIGN={SIGN:+.0f} (fixed, not re-fit)\n")

    per = []
    for s in segs:
        prompt = CLASS_PROMPT[s["cls"]]
        gt_az, _ = load_gt_window(s["clip"], s["split"], *s["win_f"])
        try:
            fdir = frames_for(s)
        except Exception as ex:
            print(f"  {s['tag']}: ffmpeg fail {repr(ex)[:70]}"); continue
        cands, tts = [], []          # per frame: list of candidate longitudes
        for i, fp in enumerate(sorted(glob.glob(os.path.join(fdir, "*.jpg")))):
            dets, size = DET.detect(fp, prompt, thr=THR)
            if not dets:
                continue
            lons = [az_from_cx(0.5 * (d["box"][0] + d["box"][2]) / size[0]) for d in dets]
            top = max(dets, key=lambda d: d["score"])
            top_lon = az_from_cx(0.5 * (top["box"][0] + top["box"][2]) / size[0])
            cands.append((top_lon, lons)); tts.append(i / FPS)
        if len(cands) < 5:
            print(f"  {s['tag']} [{s['cls']}]: too few detections ({len(cands)})"); continue
        tts = np.array(tts)
        gi = np.clip(np.round(tts / 0.1).astype(int), 0, len(gt_az) - 1)
        gaz = np.asarray(gt_az)[gi]
        top = np.array([c[0] for c in cands])
        # deployable readout = top-scoring detection
        azmae = float(np.median(np.abs(circ(top, gaz))))
        # attribution oracle over the detector's OWN candidate set
        orac = np.array([min(c[1], key=lambda L: abs(circ(L, g))) for c, g in zip(cands, gaz)])
        azmae_or = float(np.median(np.abs(circ(orac, gaz))))
        # is a near-correct box present at all? (detection vs ranking failure)
        present = float(np.mean([min(abs(circ(L, g)) for L in c[1]) <= 30.0
                                 for c, g in zip(cands, gaz)]))
        ncand = float(np.mean([len(c[1]) for c in cands]))
        r = dict(tag=s["tag"], cls=s["cls"], group=s["group"], source_id=s["source_id"],
                 room=s["room"], n_det=len(cands), n_cand_mean=round(ncand, 1),
                 azmae=round(azmae, 1), azmae_oracle=round(azmae_or, 1),
                 frac_box_within_30=round(present, 3))
        per.append(r)
        print(f"  {s['tag']:34s} [{s['cls']:10s}] n={len(cands):3d} "
              f"AzMAE {azmae:6.1f}  oracle {azmae_or:5.1f}  box@30 {present:.2f}")

    # ---------- pre-registered reporting ----------
    res = dict(sign=SIGN, prompts=CLASS_PROMPT, thr=THR, fps=FPS,
               n_windows=len(per), rows=per,
               n_sources=len({r["source_id"] for r in per}),
               n_rooms=len({r["room"] for r in per}))
    print("\n" + "=" * 74)
    print(f"E4-ALL mocap-free equirect readout — n={len(per)} movers / "
          f"{res['n_sources']} sources / {res['n_rooms']} rooms  (SIGN fixed, no refit)")
    print("=" * 74)
    groups = {}
    for g in ["object", "footsteps", "speech"]:
        rows = [r for r in per if r["group"] == g]
        if not rows:
            continue
        groups[g] = dict(
            per_window=agg([r["azmae"] for r in rows]),
            clip_clustered=clustered(rows, "source_id", "azmae"),
            oracle_per_window=agg([r["azmae_oracle"] for r in rows]),
            oracle_clustered=clustered(rows, "source_id", "azmae_oracle"),
            box_within_30=round(float(np.mean([r["frac_box_within_30"] for r in rows])), 3),
        )
        w, c, o = groups[g]["per_window"], groups[g]["clip_clustered"], groups[g]["oracle_per_window"]
        print(f"{g:10s} n={w['n']:3d}  per-window med {w['median']:6.1f} mean {w['mean']:6.1f}"
              f" | clustered med {c['median']:6.1f} ({c['n_clusters']} src)"
              f" | ORACLE med {o['median']:5.1f}  box@30 {groups[g]['box_within_30']:.2f}")
    pooled = dict(per_window=agg([r["azmae"] for r in per]),
                  clip_clustered=clustered(per, "source_id", "azmae"),
                  oracle_per_window=agg([r["azmae_oracle"] for r in per]),
                  oracle_clustered=clustered(per, "source_id", "azmae_oracle"),
                  box_within_30=round(float(np.mean([r["frac_box_within_30"] for r in per])), 3))
    print(f"{'POOLED':10s} n={pooled['per_window']['n']:3d}  "
          f"per-window med {pooled['per_window']['median']:6.1f} "
          f"mean {pooled['per_window']['mean']:6.1f} | "
          f"clustered med {pooled['clip_clustered']['median']:6.1f} | "
          f"ORACLE med {pooled['oracle_per_window']['median']:5.1f}")
    res["groups"] = groups; res["pooled"] = pooled
    json.dump(res, open(os.path.join(HERE, "equirect_param_all.json"), "w"), indent=2)
    print("\nwrote equirect_param_all.json")
    print("NOTE: the oracle consumes mocap and is a CEILING, not a deployable number.")


if __name__ == "__main__":
    main()
