"""E5-E — was the correct face ever scored, and does face SIZE explain the failure?

Two questions that decide how to read E5-B/C/D, answered in one detection pass.

Q1  PIPELINE OR MODEL?
    Every ASD arm chose among tracks surviving a fixed MIN_TRACK=0.30 coverage filter, which was
    never tuned. If the correct face never reaches the scorer, the negatives indict the pipeline,
    not TalkNet. So: drop the filter, find the track whose azimuth actually matches mocap, and ask
    where TalkNet ranks it.

      - correct track absent even unfiltered -> detector/tracker failure
      - present but filtered out at 0.30     -> our filter, a bug we introduced
      - present and scored but ranked low    -> TalkNet failure, and the negatives stand

Q2  DOES RESOLUTION EXPLAIN IT?
    Every arm ran on median 63 px faces, and the standing hypothesis is that this is simply too
    small. But segment fold3_room6_mix004_995 has 194 px faces and ASD still failed at 161.5 deg,
    which already strains that story. Test it properly: correlate face size against whether
    TalkNet ranks the correct track first, and against its score margin.

Nothing here is a new method. It is an audit of the ones already run.
"""
from __future__ import annotations
import os, sys, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.join(HERE, "talknet_repo"), os.path.join(HERE, "..", "E4_param_method"),
          os.path.join(HERE, "..", "V1b_phase2"), os.path.join(HERE, "..", "E2_detector_seeded")):
    sys.path.insert(0, p)

import e5b_asd_rerank as B                                       # noqa: E402
from talkNet import talkNet                                      # noqa: E402

CORRECT_TOL = 30.0        # a track counts as "correct" if its median azimuth error is within this
LOOSE_MIN_TRACK = 0.05    # effectively unfiltered
OUT = os.path.join(HERE, "e5e_track_audit.json")


def main():
    s = talkNet()
    s.loadParameters(os.path.join(HERE, "talknet_repo", "pretrain_TalkSet.model"))
    s.eval()

    rows = []
    for seg in B.select_speech_segments():
        tag = seg["tag"]; t0, t1 = seg["win_t"]; f0, f1 = seg["win_f"]
        fps = B.frames_25fps(seg["clip"], seg["split"], t0, t1, tag)
        per, size = B.detect_faces(fps); W, H = size
        gt = np.asarray(B.load_gt_window(seg["clip"], seg["split"], f0, f1)[0])
        af = B.mfcc_16k(seg["clip"], seg["split"], t0, t1)
        n = len(fps)

        def gt_at(fi):
            return float(gt[int(np.clip(round((fi / B.FPS) / 0.1), 0, len(gt) - 1))])

        def az_of(cx):
            return B.az_from_equirect_cx(cx / W, B.SIGN)

        all_tracks = B.link_tracks(per, W)
        info = []
        for tr in all_tracks:
            cov = len(tr["frames"]) / n
            if cov < LOOSE_MIN_TRACK:
                continue
            errs = [abs(float(B.circ(az_of(tr["frames"][fi][0]), gt_at(fi))))
                    for fi in sorted(tr["frames"])]
            px = np.median([tr["frames"][fi][2][3] - tr["frames"][fi][2][1]
                            for fi in tr["frames"]])
            vf = B.face_seq(tr, fps)
            sc = B.talknet_score(s, af, vf) if vf is not None else None
            info.append(dict(cov=round(cov, 2), err=round(float(np.median(errs)), 1),
                             px=round(float(px), 1), score=None if sc is None else round(sc, 3)))

        if not info:
            print(f"  {tag}: no tracks at all"); continue

        correct = [t for t in info if t["err"] <= CORRECT_TOL]
        scored_strict = [t for t in info if t["cov"] >= B.MIN_TRACK and t["score"] is not None]
        scored_loose = [t for t in info if t["score"] is not None]
        corr_in_strict = [t for t in scored_strict if t["err"] <= CORRECT_TOL]
        corr_in_loose = [t for t in scored_loose if t["err"] <= CORRECT_TOL]

        # where does TalkNet rank the best correct track, among all scored tracks (loose)?
        rank = None
        if corr_in_loose:
            order = sorted(scored_loose, key=lambda t: -t["score"])
            best_corr = max(corr_in_loose, key=lambda t: t["score"])
            rank = order.index(best_corr) + 1

        verdict = ("no correct track exists" if not correct else
                   "correct track FILTERED OUT at 0.30" if correct and not corr_in_strict else
                   f"correct track scored, TalkNet rank {rank}/{len(scored_loose)}")
        rows.append(dict(tag=tag, n_tracks=len(info), n_correct=len(correct),
                         n_scored_strict=len(scored_strict), n_scored_loose=len(scored_loose),
                         correct_in_strict=len(corr_in_strict), rank_of_correct=rank,
                         med_face_px=round(float(np.median([t["px"] for t in info])), 1),
                         best_correct_px=round(max((t["px"] for t in correct), default=0), 1),
                         verdict=verdict, tracks=info))
        print(f"  {tag:30s} tracks {len(info):2d}  correct {len(correct):2d}  "
              f"scored@0.30 {len(scored_strict):2d}  -> {verdict}")

    print("\n=== Q1: pipeline or model? ===")
    for k, lab in ((lambda r: r["n_correct"] == 0, "no correct track exists (detector/tracker)"),
                   (lambda r: r["n_correct"] > 0 and r["correct_in_strict"] == 0,
                    "correct track FILTERED OUT by MIN_TRACK=0.30 (our bug)"),
                   (lambda r: r["correct_in_strict"] > 0, "correct track was scored (model's call)")):
        hits = [r["tag"] for r in rows if k(r)]
        print(f"  {lab:52s} {len(hits)}/{len(rows)}")

    scored = [r for r in rows if r["rank_of_correct"]]
    if scored:
        rk = np.array([r["rank_of_correct"] for r in scored], float)
        nt = np.array([r["n_scored_loose"] for r in scored], float)
        print(f"\n  TalkNet rank of the correct track: median {np.median(rk):.1f} "
              f"of {np.median(nt):.1f} scored;  ranked #1 in {(rk == 1).sum()}/{len(rk)}")
        print(f"  chance of rank #1 if ordering were random: {np.mean(1.0/nt):.2f}")

    print("\n=== Q2: does face size explain it? ===")
    if len(scored) > 2:
        px = np.array([r["med_face_px"] for r in scored], float)
        top1 = (np.array([r["rank_of_correct"] for r in scored], float) == 1).astype(float)
        print(f"  corr(median face px, correct-ranked-first) = "
              f"{np.corrcoef(px, top1)[0, 1]:+.3f}")
        for r in sorted(scored, key=lambda r: -r["med_face_px"]):
            print(f"    {r['tag']:30s} {r['med_face_px']:6.0f} px   rank "
                  f"{r['rank_of_correct']}/{r['n_scored_loose']}")

    json.dump(dict(correct_tol=CORRECT_TOL, loose_min_track=LOOSE_MIN_TRACK,
                   strict_min_track=B.MIN_TRACK, rows=rows), open(OUT, "w"), indent=1)
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
