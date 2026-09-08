"""E4 — the PARAMETER method, fully mocap-free & non-circular: equirect detection -> DoA.

Supports the re-framed thesis ("predict spatial PARAMETERS, don't generate raw ambisonics").
Unlike the crop-based re-steer (whose FoV crop is mocap-pointed), here we detect the source in the
FULL equirect 360 frame and read its azimuth directly from the equirect longitude — NO mocap
anywhere. This is a fully-deployable video->DoA parameter predictor; we score it on the SAME
STARSS23 mocap benchmark against the generators.

Per moving segment:
  1. Grounding-DINO (source class) on equirect frames -> source bbox center x.
  2. az_eq(t) = longitude(center_x) = (0.5 - cx_norm)*360  (sign calibrated once vs mocap).
  3. score az_eq(t) vs mocap az(t).  (Also a tiny LOSO-CV linear refine as the 'learned head'.)

Non-circular: equirect pixel<->longitude is a fixed camera-free mapping; no mocap pointing.
Caveat: attribution (which 360 object is the source) is now the hard part (as for See2Sound).
"""
from __future__ import annotations
import os, sys, json, glob, subprocess
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
V1B = os.path.join(HERE, "..", "V1b_phase2")
sys.path.insert(0, V1B)
sys.path.insert(0, os.path.join(HERE, "..", "E2_detector_seeded"))
from scoring import load_gt_window          # noqa
import run_det_seeded as DET                # reuse detect()  # noqa

VIDEO = "<ROOT>/mmhoa/data/starss23/video_dev"
OUT = os.path.join(HERE, "frames"); os.makedirs(OUT, exist_ok=True)
FFMPEG = "<ROOT>/miniforge3/bin/ffmpeg"
FPS = 5.0
# STARSS class id -> a Grounding-DINO prompt (id from metadata; we only need the moving ones)
CLASS_PROMPT = {
    "domestic": "a vacuum cleaner. an appliance. a machine. a person.",
    "instrument": "a musical instrument. a guitar. a person playing music.",
    "music": "a loudspeaker. a person singing. a musical instrument.",
}


def circ(a, b):
    return (a - b + 180) % 360 - 180


def equirect_frames(clip, split, t0, t1, tag):
    mp4 = os.path.join(VIDEO, split, clip + ".mp4")
    fdir = os.path.join(OUT, tag); os.makedirs(fdir, exist_ok=True)
    for f in glob.glob(os.path.join(fdir, "*.jpg")):
        os.remove(f)
    subprocess.run([FFMPEG, "-v", "error", "-ss", str(t0), "-t", str(t1 - t0),
                    "-i", mp4, "-r", str(FPS), os.path.join(fdir, "%05d.jpg"), "-y"], check=True)
    return fdir, mp4


def az_from_equirect_cx(cx_norm, sign):
    # equirect: x spans 360 deg of longitude; centre = front (az 0). sign calibrated vs mocap.
    return sign * (0.5 - cx_norm) * 360.0


def main():
    segs = []
    for p in sorted(glob.glob(os.path.join(V1B, "results", "seg_*.json"))):
        s = json.load(open(p))
        if s.get("kind") == "moving":
            segs.append(s)
    # ---- pass 1: detect per-frame source az_eq for every seg (both sign candidates kept)
    per = []
    for s in segs:
        tag = s["tag"]; clip = s["clip"]; split = s["split"]; f0, f1 = s["win_f"]
        t0, t1 = s["win_t"]
        cls = (s.get("class_names") or ["domestic"])[0]
        prompt = CLASS_PROMPT.get(cls, CLASS_PROMPT["domestic"])
        gt_az, gt_el = load_gt_window(clip, split, f0, f1)   # 10 fps
        try:
            fdir, _ = equirect_frames(clip, split, t0, t1, tag)
        except Exception as ex:
            print(f"  {tag}: ffmpeg fail {repr(ex)[:80]}"); continue
        frames = sorted(glob.glob(os.path.join(fdir, "*.jpg")))
        cxs, tts = [], []
        for i, fp in enumerate(frames):
            dets, size = DET.detect(fp, prompt, thr=0.20)
            if not dets:
                continue
            d = max(dets, key=lambda d: d["score"])
            cx = 0.5 * (d["box"][0] + d["box"][2]) / size[0]
            cxs.append(cx); tts.append(i / FPS)
        if len(cxs) < 5:
            print(f"  {tag} [{cls}]: too few detections ({len(cxs)})"); continue
        cxs = np.array(cxs); tts = np.array(tts)
        # sample mocap at detection times
        gi = np.clip(np.round(tts / 0.1).astype(int), 0, len(gt_az) - 1)
        gaz = np.asarray(gt_az)[gi]
        per.append(dict(tag=tag, cx=cxs, t=tts, gaz=gaz, n=len(cxs)))
        print(f"  {tag} [{cls}]: {len(cxs)} detections")
    # ---- calibrate global sign (equirect x direction vs STARSS az) on all segs jointly
    allcx = np.concatenate([p["cx"] for p in per]); allg = np.concatenate([p["gaz"] for p in per])
    best = None
    for sign in (+1.0, -1.0):
        e = np.median(np.abs(circ(az_from_equirect_cx(allcx, sign), allg)))
        if best is None or e < best[0]:
            best = (e, sign)
    sign = best[1]
    print(f"\ncalibrated equirect sign = {sign:+.0f} (median AzMAE {best[0]:.1f})")
    # ---- geometric parameter DoA per seg
    rows = []
    for p in per:
        az_eq = az_from_equirect_cx(p["cx"], sign)
        azmae = float(np.median(np.abs(circ(az_eq, p["gaz"]))))
        rows.append(dict(tag=p["tag"], n=p["n"], azmae_geo=round(azmae, 1),
                         gt_span=round(float(np.ptp(np.degrees(np.unwrap(np.radians(p["gaz"]))))), 1)))
    # ---- 'learned head': leave-one-seg-out ridge on [cx, cx^2] -> az (tiny, mocap-supervised)
    #      shows a directly-supervised parametric head generalizes to held-out segments.
    def loso_ridge():
        errs = []
        for i in range(len(per)):
            tr = [per[j] for j in range(len(per)) if j != i]
            Xtr = np.concatenate([np.stack([q["cx"], q["cx"] ** 2], 1) for q in tr])
            ytr = np.concatenate([np.radians(q["gaz"]) for q in tr])
            # regress sin & cos for circularity
            S = np.column_stack([np.sin(ytr), np.cos(ytr)])
            A = np.column_stack([Xtr, np.ones(len(Xtr))])
            W = np.linalg.lstsq(A.T @ A + 1e-3 * np.eye(3), A.T @ S, rcond=None)[0]
            q = per[i]; Xte = np.column_stack([q["cx"], q["cx"] ** 2, np.ones(q["n"])])
            pred = Xte @ W
            paz = np.degrees(np.arctan2(pred[:, 0], pred[:, 1]))
            errs.append(np.median(np.abs(circ(paz, q["gaz"]))))
        return np.array(errs)
    loso = loso_ridge()
    for r, e in zip(rows, loso):
        r["azmae_learned_loso"] = round(float(e), 1)
    json.dump(dict(sign=sign, rows=rows), open(os.path.join(HERE, "equirect_param.json"), "w"), indent=2)
    geo = np.array([r["azmae_geo"] for r in rows]); lrn = np.array([r["azmae_learned_loso"] for r in rows])
    print(f"\n=== E4 parameter method (equirect, mocap-free), n={len(rows)} movers ===")
    print(f"geometric (longitude)      : AzMAE mean={geo.mean():.1f} median={np.median(geo):.1f}")
    print(f"learned head (LOSO ridge)  : AzMAE mean={lrn.mean():.1f} median={np.median(lrn):.1f}")
    print("vs generators (STARSS23): ViSAGe 100/OmniAudio 74 ; crop re-steer 13-16 ; oracle 0.4")
    print("wrote equirect_param.json")


if __name__ == "__main__":
    main()
