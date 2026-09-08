"""E5-J — does track LENGTH buy TalkNet confidence? (verifying our own asserted mechanism)

WHY
    `E5GH_RECONCILIATION_2026-08-14.md` explains the E5-G/E5-H disagreement by asserting: "a long
    wrong face track outscores the short right one -- the score is a mean over the track, so length
    buys confidence." That is a mechanism claim in a released artefact and it was never measured.
    This measures it.

WHAT IT MEASURES
    For every scored face track in every speech segment, under BOTH linkers: track length (frames),
    TalkNet score, and the track's azimuth error against mocap (used only to label a track correct
    or wrong AFTER scoring -- never in selection).

    If the assertion holds we expect corr(length, score) > 0, and specifically that under the
    gap-tolerant linker the winning track is longer but not more accurate.

NOT A FIX
    Nothing here changes a selection rule, and no hyperparameter is swept. It is a diagnostic for
    the honesty of a sentence we already published.
"""
from __future__ import annotations
import os, sys, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.join(HERE, "talknet_repo"), os.path.join(HERE, "..", "E4_param_method"),
          os.path.join(HERE, "..", "V1b_phase2"), os.path.join(HERE, "..", "E2_detector_seeded")):
    sys.path.insert(0, p)

import e5b_asd_rerank as B                                        # noqa: E402
import e5h_gap_tracking as H                                      # noqa: E402
import e5i_identity_propagation as I                              # noqa: E402
from talkNet import talkNet                                       # noqa: E402

OUT = os.path.join(HERE, "e5j_length_vs_score.json")


def main():
    net = talkNet()
    net.loadParameters(os.path.join(HERE, "talknet_repo", "pretrain_TalkSet.model"))
    net.eval()
    rows = []
    for seg in B.select_speech_segments():
        tag = seg["tag"]
        fps, per, W, af = I.face_stage(seg)
        gt = np.asarray(B.load_gt_window(seg["clip"], seg["split"], *seg["win_f"])[0])
        n = len(fps)

        def gt_at(fi):
            return float(gt[int(np.clip(round((fi / B.FPS) / 0.1), 0, len(gt) - 1))])

        for lname, linker in (("strict", B.link_tracks), ("gap", H.link_tracks_gap)):
            for tr in linker(per, W):
                if len(tr["frames"]) < I.MIN_TRACK * n:
                    continue
                vf = B.face_seq(tr, fps)
                if vf is None:
                    continue
                sc = B.talknet_score(net, af, vf)
                if sc is None:
                    continue
                errs = [abs(float(B.circ(B.az_from_equirect_cx(tr["frames"][fi][0] / W, B.SIGN),
                                         gt_at(fi)))) for fi in tr["frames"]]
                rows.append(dict(tag=tag, linker=lname, length=len(tr["frames"]),
                                 frac=round(len(tr["frames"]) / n, 3), score=round(sc, 4),
                                 err=round(float(np.median(errs)), 1)))
            print(f"  {tag:28s} {lname:6s} {sum(1 for r in rows if r['tag']==tag and r['linker']==lname)} tracks")

    out = {"rows": rows}
    for lname in ("strict", "gap"):
        R = [r for r in rows if r["linker"] == lname]
        L = np.array([r["length"] for r in R], float)
        S = np.array([r["score"] for r in R], float)
        E = np.array([r["err"] for r in R], float)
        # winner per segment, and whether the winner is the most accurate available track
        win_len, win_err, best_err, longer_than_best = [], [], [], []
        for tag in sorted({r["tag"] for r in R}):
            T = [r for r in R if r["tag"] == tag]
            w = max(T, key=lambda r: r["score"])
            b = min(T, key=lambda r: r["err"])
            win_len.append(w["length"]); win_err.append(w["err"]); best_err.append(b["err"])
            longer_than_best.append(w["length"] > b["length"])
        out[lname] = dict(
            n_tracks=len(R),
            corr_length_score=round(float(np.corrcoef(L, S)[0, 1]), 3),
            corr_length_err=round(float(np.corrcoef(L, E)[0, 1]), 3),
            winner_median_length=float(np.median(win_len)),
            winner_median_err=round(float(np.median(win_err)), 1),
            best_available_median_err=round(float(np.median(best_err)), 1),
            winner_longer_than_most_accurate=f"{sum(longer_than_best)}/{len(longer_than_best)}")
        print(f"\n=== {lname} ===")
        for k, v in out[lname].items():
            print(f"  {k:34s} {v}")
    json.dump(out, open(OUT, "w"), indent=1)
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
