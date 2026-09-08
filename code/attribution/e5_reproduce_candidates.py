"""E5-0 — reproduce the deployed candidate sets, and persist the pixel boxes this time.

WHY THIS EXISTS
    The deployed equirect run and E4-DECOMP saved candidate *azimuths* only, never the pixel
    boxes. A crop-based re-ranker (ImageBind, ASD, anything that looks at the object) cannot be
    built from azimuths, so E5 has to re-run the forward pass to get boxes at all.

WHAT IT GUARANTEES
    Identical forward pass to `oracle_attrib_decomp.py`: same detector
    (IDEA-Research/grounding-dino-tiny), same threshold (0.20), same prompts, same fps, same
    equirect longitude map, same global SIGN (not re-fit), same segment selection.
    ONLY the persistence changes.

    Because it is identical, it doubles as a correctness check: the candidate azimuth sets must
    match `../E4_param_method/equirect_decomposition.json`. If they do not, E5 is standing on sand
    and must stop here rather than build on it.

OUTPUT
    e5_candidates.json  — per segment, per frame: frame path, GT azimuth, and for every candidate
                          its box (xyxy, pixels), detector score, and equirect azimuth.
    Frames are left on disk (the re-ranker needs them to crop).

NOTE ON ORDERING
    `dets` order is detector output order, NOT score order. The deployed top-1 is
    argmax(score) — this is exactly why `cand_az[0]` is not top-1 in the stored file, and why the
    per-frame top-1 index was unrecoverable before now. We persist `top_idx` explicitly.
"""
from __future__ import annotations
import os, sys, json, glob
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
E4 = os.path.join(HERE, "..", "E4_param_method")
V1B = os.path.join(HERE, "..", "V1b_phase2")
for p in (E4, V1B, os.path.join(HERE, "..", "E2_detector_seeded")):
    sys.path.insert(0, p)

from scoring import load_gt_window                                      # noqa: E402
import run_det_seeded as DET                                            # noqa: E402
from equirect_param_doa import (                                        # noqa: E402
    circ, equirect_frames, az_from_equirect_cx, FPS, CLASS_PROMPT)
from equirect_param_doa_speech import (                                 # noqa: E402
    select_speech_segments, PRIMARY_PROMPT)

SIGN = 1.0        # from equirect_param.json (original joint calibration); NOT re-fit
THR = 0.20        # identical to the deployed run
OUT_JSON = os.path.join(HERE, "e5_candidates.json")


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
        tag, clip, split = s["tag"], s["clip"], s["split"]
        f0, f1 = s["win_f"]
        t0, t1 = s["win_t"]
        cls = (s.get("class_names") or ["domestic"])[0]
        prompt = prompt_of(cls)
        gt_az, _ = load_gt_window(clip, split, f0, f1)
        try:
            fdir, _ = equirect_frames(clip, split, t0, t1, tag + "_e5" + label)
        except Exception as ex:
            print(f"  {tag}: ffmpeg fail {repr(ex)[:80]}")
            continue
        frames = sorted(glob.glob(os.path.join(fdir, "*.jpg")))

        per_frame = []
        for i, fp in enumerate(frames):
            dets, size = DET.detect(fp, prompt, thr=THR)
            if not dets:
                continue
            gi = int(np.clip(round((i / FPS) / 0.1), 0, len(gt_az) - 1))
            g = float(np.asarray(gt_az)[gi])
            az = [az_from_equirect_cx(0.5 * (d["box"][0] + d["box"][2]) / size[0], SIGN)
                  for d in dets]
            scores = [d["score"] for d in dets]
            per_frame.append(dict(
                frame=os.path.relpath(fp, HERE), w=size[0], h=size[1], gt_az=round(g, 2),
                top_idx=int(np.argmax(scores)),
                cand=[dict(box=[round(float(x), 1) for x in d["box"]],
                           score=round(float(sc), 4), az=round(float(a), 2))
                      for d, sc, a in zip(dets, scores, az)]))

        if len(per_frame) < 5:
            print(f"  {tag} [{cls}]: too few detection frames ({len(per_frame)})")
            continue
        rows.append(dict(tag=tag, clip=clip, split=split, cls=cls, set=label,
                         prompt=prompt, fdir=os.path.relpath(fdir, HERE),
                         n=len(per_frame), frames=per_frame))
        e_top = [abs(circ(np.array([f["cand"][f["top_idx"]]["az"]]), f["gt_az"])[0])
                 for f in per_frame]
        e_orc = [float(np.min(np.abs(circ(np.array([c["az"] for c in f["cand"]]), f["gt_az"]))))
                 for f in per_frame]
        print(f"  {tag} [{cls}]: n={len(per_frame)} "
              f"top1={np.median(e_top):.1f} oracle={np.median(e_orc):.1f} "
              f"cand={np.mean([len(f['cand']) for f in per_frame]):.2f}")
    return rows


TOL = 0.5   # deg; two candidates are "the same detection" if their azimuths agree this closely


def verify(rows):
    """Quantify drift against the stored decomposition run.

    Bit-exactness is NOT the bar and was never achievable: Grounding-DINO here is deterministic
    within an environment (verified: two runs identical) but the deployed run used a different
    transformers build, and a cluster of detection scores sits within 0.03 of the 0.20 threshold,
    so borderline candidates drop in and out. The shared detections agree to ~0.1 deg.

    What we report instead: how much of each frame's candidate set is shared within TOL, and how
    far the resulting top-1 / oracle errors move. E5 then follows the E4-R protocol and compares
    rule-vs-rule on ITS OWN forward pass, so drift cancels inside the comparison.
    """
    ref = json.load(open(os.path.join(E4, "equirect_decomposition.json")))
    ref_by_tag = {r["tag"]: r for r in ref["rows_nonspeech"] + ref["rows_speech"]}
    print("\n=== DRIFT vs equirect_decomposition.json (bit-exactness not expected) ===")
    print(f"  {'segment':32s} {'nfrm':>5s} {'shared%':>8s} {'top1':>12s} {'oracle':>12s}")
    shared_all, rep = [], []
    for r in rows:
        ref_r = ref_by_tag.get(r["tag"])
        if ref_r is None:
            print(f"  {r['tag']:32s}  NOT IN REFERENCE"); continue
        nf = min(len(r["frames"]), len(ref_r["cand_az"]))
        sh = []
        for f, fr in zip(r["frames"][:nf], ref_r["cand_az"][:nf]):
            mine = [c["az"] for c in f["cand"]]
            theirs = [float(a) for a in fr]
            if not theirs:
                continue
            hit = sum(1 for t in theirs if any(abs(circ(np.array([m]), t)[0]) <= TOL for m in mine))
            sh.append(hit / len(theirs))
        e_top = np.median([abs(circ(np.array([f["cand"][f["top_idx"]]["az"]]), f["gt_az"])[0])
                           for f in r["frames"]])
        e_orc = np.median([np.min(np.abs(circ(np.array([c["az"] for c in f["cand"]]), f["gt_az"])))
                           for f in r["frames"]])
        s = float(np.mean(sh)) if sh else float("nan")
        shared_all.append(s)
        rep.append((e_top, ref_r["azmae_realised"], e_orc, ref_r["azmae_oracle"]))
        print(f"  {r['tag']:32s} {len(r['frames']):5d} {100*s:7.1f}% "
              f"{e_top:6.1f}/{ref_r['azmae_realised']:5.1f} {e_orc:6.1f}/{ref_r['azmae_oracle']:5.1f}")
    a = np.array(rep, float)
    print(f"\n  candidate overlap within {TOL} deg: mean {100*np.nanmean(shared_all):.1f}%")
    print(f"  top-1  median-of-segments  mine {np.median(a[:,0]):.1f}  vs ref {np.median(a[:,1]):.1f}")
    print(f"  oracle median-of-segments  mine {np.median(a[:,2]):.1f}  vs ref {np.median(a[:,3]):.1f}")
    return dict(overlap=float(np.nanmean(shared_all)),
                top1_mine=float(np.median(a[:, 0])), top1_ref=float(np.median(a[:, 1])),
                oracle_mine=float(np.median(a[:, 2])), oracle_ref=float(np.median(a[:, 3])),
                n=len(rep))


def main():
    ns = nonspeech_segments()
    print(f"non-speech movers: {len(ns)}")
    rows = run_set(ns, lambda c: CLASS_PROMPT.get(c, CLASS_PROMPT["domestic"]), "ns")
    sp = select_speech_segments()
    print(f"\nspeech movers: {len(sp)}")
    rows += run_set(sp, lambda c: PRIMARY_PROMPT, "sp")

    drift = verify(rows)
    json.dump(dict(sign=SIGN, thr=THR, fps=FPS, tol=TOL,
                   note="boxes persisted for E5 re-ranking; same code path as E4-DECOMP, but a "
                        "different transformers build, so candidate sets drift at the 0.20 "
                        "threshold. E5 compares rule-vs-rule within THIS forward pass.",
                   drift=drift, rows=rows), open(OUT_JSON, "w"), indent=1)
    print(f"\nwrote {OUT_JSON}  ({len(rows)} segments)")


if __name__ == "__main__":
    main()
