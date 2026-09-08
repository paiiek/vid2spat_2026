"""E4-DECOMP — split the mocap-free equirect error into ATTRIBUTION vs GEOMETRY.

Strict re-run of `equirect_param_doa.py` / `equirect_param_doa_speech.py` with exactly ONE
change: per frame, instead of taking the highest-scoring detection, we take the detection whose
equirect longitude is closest to the mocap azimuth (ORACLE ATTRIBUTION over the detector's own
candidate set). Detector, threshold, prompts, frame rate, longitude mapping, global sign, segment
selection and scoring are all unchanged; both conditions are computed from the SAME forward pass.

  realised (top-score)  = the deployable, fully mocap-free number (reproduces the published runs)
  oracle   (closest)    = the geometric readout's own accuracy, given correct attribution
  realised - oracle     = the attribution cost

ORACLE USES MOCAP -> it is a ceiling/diagnostic, never a deployable result.

Also reports detector RECALL: fraction of frames in which ANY candidate lands within
15/30/45 deg of the mocap azimuth (i.e. is the right object even present?).
"""
from __future__ import annotations
import os, sys, json, glob
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
V1B = os.path.join(HERE, "..", "V1b_phase2")
sys.path.insert(0, HERE)
sys.path.insert(0, V1B)
sys.path.insert(0, os.path.join(HERE, "..", "E2_detector_seeded"))
from scoring import load_gt_window                     # noqa
import run_det_seeded as DET                           # noqa
from equirect_param_doa import circ, equirect_frames, az_from_equirect_cx, FPS, CLASS_PROMPT  # noqa
from equirect_param_doa_speech import select_speech_segments, PRIMARY_PROMPT  # noqa

SIGN = 1.0          # from equirect_param.json (original joint calibration); NOT re-fit
THR = 0.20
RECALL_TOL = (15.0, 30.0, 45.0)


def nonspeech_segments():
    segs = []
    for p in sorted(glob.glob(os.path.join(V1B, "results", "seg_*.json"))):
        s = json.load(open(p))
        if s.get("kind") == "moving":
            segs.append(s)
    return segs


def run_set(segs, prompt_of, label):
    rows = []
    for s in segs:
        tag = s["tag"]; clip = s["clip"]; split = s["split"]
        f0, f1 = s["win_f"]; t0, t1 = s["win_t"]
        cls = (s.get("class_names") or ["domestic"])[0]
        prompt = prompt_of(cls)
        gt_az, _ = load_gt_window(clip, split, f0, f1)
        try:
            fdir, _ = equirect_frames(clip, split, t0, t1, tag + "_dec" + label)
        except Exception as ex:
            print(f"  {tag}: ffmpeg fail {repr(ex)[:80]}"); continue
        frames = sorted(glob.glob(os.path.join(fdir, "*.jpg")))
        e_real, e_orc, ncand, cands, gts = [], [], [], [], []
        for i, fp in enumerate(frames):
            dets, size = DET.detect(fp, prompt, thr=THR)
            if not dets:
                continue
            gi = int(np.clip(round((i / FPS) / 0.1), 0, len(gt_az) - 1))
            g = float(np.asarray(gt_az)[gi])
            az = np.array([az_from_equirect_cx(0.5 * (d["box"][0] + d["box"][2]) / size[0], SIGN)
                           for d in dets])
            err = np.abs(circ(az, g))
            top = int(np.argmax([d["score"] for d in dets]))
            e_real.append(float(err[top])); e_orc.append(float(err.min()))
            ncand.append(len(dets))
            cands.append([round(float(x), 2) for x in az]); gts.append(round(g, 2))
        if len(e_real) < 5:
            print(f"  {tag} [{cls}]: too few detections ({len(e_real)})"); continue
        e_real = np.array(e_real); e_orc = np.array(e_orc)
        rows.append(dict(
            tag=tag, clip=clip, cls=cls, set=label, n=len(e_real),
            n_cand_mean=round(float(np.mean(ncand)), 2),
            azmae_realised=round(float(np.median(e_real)), 1),
            azmae_oracle=round(float(np.median(e_orc)), 1),
            attribution_cost=round(float(np.median(e_real) - np.median(e_orc)), 1),
            frac_top_is_best=round(float(np.mean(e_real <= e_orc + 1e-9)), 3),
            **{f"recall_{int(t)}": round(float(np.mean(e_orc <= t)), 3) for t in RECALL_TOL},
            cand_az=cands, gt_az=gts,
        ))
        print(f"  {tag} [{cls}]: n={len(e_real)} realised={rows[-1]['azmae_realised']} "
              f"oracle={rows[-1]['azmae_oracle']} cand={rows[-1]['n_cand_mean']} "
              f"recall30={rows[-1]['recall_30']}")
    return rows


def stats(rows, key):
    v = np.array([r[key] for r in rows], float)
    byclip = {}
    for r in rows:
        byclip.setdefault(r["clip"], []).append(r[key])
    cm = np.array([np.mean(x) for x in byclip.values()])
    return dict(n=len(v), median=round(float(np.median(v)), 1), mean=round(float(v.mean()), 1),
                n_clips=len(cm), clip_median=round(float(np.median(cm)), 1),
                clip_mean=round(float(cm.mean()), 1))


def block(rows):
    return {k: stats(rows, k) for k in ("azmae_realised", "azmae_oracle")}


def main():
    ns = nonspeech_segments()
    print(f"non-speech movers: {len(ns)}")
    rows_ns = run_set(ns, lambda c: CLASS_PROMPT.get(c, CLASS_PROMPT["domestic"]), "ns")
    sp = select_speech_segments()
    print(f"\nspeech movers: {len(sp)}")
    rows_sp = run_set(sp, lambda c: PRIMARY_PROMPT, "sp")

    out = dict(sign=SIGN, thr=THR, fps=FPS,
               note="oracle attribution uses mocap -> ceiling/diagnostic, NOT deployable",
               rows_nonspeech=rows_ns, rows_speech=rows_sp,
               stats=dict(nonspeech=block(rows_ns), speech=block(rows_sp),
                          pooled=block(rows_ns + rows_sp)))
    for name, rr in (("nonspeech", rows_ns), ("speech", rows_sp), ("pooled", rows_ns + rows_sp)):
        out["stats"][name]["recall"] = {
            f"recall_{int(t)}_mean_over_segments": round(
                float(np.mean([r[f"recall_{int(t)}"] for r in rr])), 3) for t in RECALL_TOL}
        out["stats"][name]["recall"]["segments_with_recall30_below_0.5"] = int(
            sum(r["recall_30"] < 0.5 for r in rr))
        out["stats"][name]["n_cand_mean"] = round(float(np.mean([r["n_cand_mean"] for r in rr])), 2)
    json.dump(out, open(os.path.join(HERE, "equirect_decomposition.json"), "w"),
              indent=2, default=float)
    print("\n=== E4 DECOMPOSITION ===")
    print(json.dumps(out["stats"], indent=2))
    print("wrote equirect_decomposition.json")


if __name__ == "__main__":
    main()
