"""T3 — the registered replication of the frozen E5-I detector arm on the 4 held-out speech windows.

Registration: ../../planning/T3_DETECTOR_ARM_PREREG_2026-08-16.md (written 2026-08-16, before any
run of this file). Nothing here may deviate from its §1 table: strict linker, TalkNet mean over
1/2/3 s blocks, MIN_TRACK 0.05, AZ_GATE 30, PATIENCE5 2, W-channel audio, scoring in the deployed
person-candidate space. The gap-tolerant linker is NOT the registered arm and is not run.

The 4 windows carry no cached forward pass (e5_candidates.json holds only the 21 tags already in
play), so the candidate stage is regenerated here with `e5_reproduce_candidates.run_set`, i.e. the
identical detector/threshold/prompt/fps/SIGN path that produced the cached file. Their published
top-1 baselines (equirect_param_all.json, quoted in the prereg) are carried alongside so forward-pass
drift is visible rather than absorbed.

ONE RUN. No second configuration (prereg §5).

Writes t3_heldout_replication.json.
"""
from __future__ import annotations
import os, sys, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
E4 = os.path.join(HERE, "..", "E4_param_method")
for p in (HERE, os.path.join(HERE, "talknet_repo"), E4,
          os.path.join(HERE, "..", "V1b_phase2"), os.path.join(HERE, "..", "E2_detector_seeded")):
    sys.path.insert(0, p)

import e5b_asd_rerank as B                       # noqa: E402
import e5_reproduce_candidates as REP            # noqa: E402
import e5i_identity_propagation as I             # noqa: E402
import equirect_param_doa_all as ALL             # noqa: E402
from talkNet import talkNet                      # noqa: E402

# prereg §3 — the 4 windows no E5 script has ever loaded, with their published top-1 baselines
HELD_OUT = {"fold3_room4_mix007_1034": 5.1, "fold3_room9_mix002_1540": 2.9,
            "fold3_room9_mix005_535": 4.5, "fold4_room10_mix005_843": 8.0}
BAR_MEDIAN = 8.0     # prereg §4 success bar: median <= worst of the 4 baselines
RADIUS = 30.0        # the paper's own correctness radius
OUT = os.path.join(HERE, "t3_heldout_replication.json")


def main():
    segs = [s for s in ALL.build_movers() if s["tag"] in HELD_OUT]
    got = {s["tag"] for s in segs}
    assert got == set(HELD_OUT), f"window selection drifted: {got ^ set(HELD_OUT)}"
    for s in segs:                       # e5_reproduce_candidates reads class_names, not cls
        s["class_names"] = [s["cls"]]
    print(f"AZ_GATE={I.AZ_GATE}  PATIENCE5={I.PATIENCE5}  MIN_TRACK={I.MIN_TRACK}  linker=strict")

    rows_cand = REP.run_set(segs, lambda cls: ALL.CLASS_PROMPT[cls], "t3")
    by_tag = {r["tag"]: r for r in rows_cand}

    net = talkNet()
    net.loadParameters(os.path.join(HERE, "talknet_repo", "pretrain_TalkSet.model"))
    net.eval()

    rows = []
    for s in segs:
        row = by_tag.get(s["tag"])
        if row is None:
            print(f"  {s['tag']}: no candidate row"); continue
        stage = I.face_stage(s)
        fx, cf = I.best_face_track(stage, net, B.link_tracks)     # strict linker only
        r = I.run_segment(row, fx, cf)
        if r is None:
            print(f"  {s['tag']}: too few candidate frames"); continue
        r["published_top1"] = HELD_OUT[s["tag"]]
        rows.append(r)
        print(f"  {r['tag']:28s} anch{r['n_anchor']:4d} cov{r['cover_ident']:5.2f}  "
              f"top1 {r['top1']:6.1f} (published {r['published_top1']:4.1f})  "
              f"E5I {r['e5i']:6.1f}  orc {r['oracle']:5.1f}")

    med = float(np.median([r["e5i"] for r in rows]))
    broke = [r["tag"] for r in rows if r["e5i"] > RADIUS and r["published_top1"] <= RADIUS]
    passed = med <= BAR_MEDIAN and not broke
    wins = sum(1 for r in rows if r["e5i"] < r["top1"] - 0.05)
    losses = sum(1 for r in rows if r["e5i"] > r["top1"] + 0.05)
    print(f"\nPRIMARY  median E5-I = {med:.1f} deg  (bar <= {BAR_MEDIAN})   broke: {broke or 'none'}")
    print(f"PRIMARY  VERDICT: {'PASS' if passed else 'FAIL'}")
    print(f"SECONDARY  win/loss vs own-pass top-1 = {wins}/{losses}   "
          f"mean identity coverage = {np.mean([r['cover_ident'] for r in rows]):.2f}")

    json.dump(dict(prereg="planning/T3_DETECTOR_ARM_PREREG_2026-08-16.md",
                   linker="strict", az_gate=I.AZ_GATE, patience5=I.PATIENCE5,
                   min_track=I.MIN_TRACK, n=len(rows),
                   primary=dict(median_e5i=round(med, 1), bar=BAR_MEDIAN,
                                broke_windows=broke, verdict="PASS" if passed else "FAIL"),
                   secondary=dict(win=wins, loss=losses,
                                  cover_ident=round(float(np.mean([r["cover_ident"] for r in rows])), 2)),
                   rows=rows), open(OUT, "w"), indent=1)
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
