"""C4 scale-up selection: expand the V1b/V1c n=12 spike to the FULL set of STARSS23
video-available single-source continuous-dominant segments.

HARD CEILING (measured, not assumed): the local STARSS23 `video_dev` subset contains only
11 clips == 11 distinct (clip, source) physical sources across 6 rooms / 3 continuous classes.
The inventory has 3,581 single-source segments but only 150 fall on a video-available clip, and
only 50 are continuous-dominant (music/instrument/domestic) with dur>=5 s. Those 50 come from
just 11 (clip,source) groups. So scaling n from 12 -> ~50 adds more *temporal windows of the
same 11 sources*, NOT new scenes. We therefore (a) take every available window to maximise the
per-window sample, and (b) downstream report BOTH per-window bootstrap CIs and cluster-robust
(per-source) aggregates so the nested structure is not hidden. The existing 12 windows are kept
byte-identical as a subset.

Each candidate inventory segment -> one 5 s window (best az-excursion sub-window, SPAN_CAP=60 so
a fixed-yaw 110-FoV crop keeps the source in frame -- ViSAGe constraint; OmniAudio is native-360
but reuses the same window for parity). kind = moving if window az-span >= 20 else static.

Writes:
  C4_scaleup/results/selected_windows_c4.json   (the full C4 set, with source_id cluster tags)
  V1b_phase2/results/selected_windows.json       (OVERWRITTEN with the superset so the existing
                                                  run_segment / extract_clips / score paths pick
                                                  it up; the 12 existing entries are unchanged)
"""
from __future__ import annotations
import json
import os
import sys
from pathlib import Path
import numpy as np

PHASE2 = "<ROOT>/mmhoa/icassp2027/spike_week12/V1b_phase2"
sys.path.insert(0, PHASE2)
import pick_windows as PW  # noqa: E402  (best_window, seg_az, CLS, WIN_F, FRAME_S, SPAN_CAP)

INV = Path("<ROOT>/mmhoa/icassp2027/spike_week12/V1b_starss23/results/single_source_inventory.json")
VIDEO = Path("<ROOT>/mmhoa/data/starss23/video_dev")
C4_OUT = Path("<ROOT>/mmhoa/icassp2027/spike_week12/C4_scaleup/results/selected_windows_c4.json")
P2_OUT = Path(PHASE2) / "results" / "selected_windows.json"

CONT = {5, 8, 9}          # domestic / music / instrument (continuous-dominant)
MOVE_SPAN = 20.0          # window az-span >= this -> "moving", else "static"
MIN_DUR = 5.0
FRAME_S = PW.FRAME_S


def have_clips():
    hv = set()
    for sp in os.listdir(VIDEO):
        d = VIDEO / sp
        if d.is_dir():
            for f in os.listdir(d):
                if f.endswith(".mp4"):
                    hv.add((sp, f[:-4]))
    return hv


def build_window(s):
    """inventory segment -> C4 window dict (schema-compatible with pick_windows.add)."""
    c, split = s["clip"], s["split"]
    az, el = PW.seg_az(c, split, s["f_start"], s["f_end"])
    wf0, wf1, span = PW.best_window(az, s["f_start"])
    wa, we = PW.seg_az(c, split, wf0, wf1)
    kind = "moving" if span >= MOVE_SPAN else "static"
    return dict(
        clip=c, split=split, source=s["source"], kind=kind,
        classes=s["classes"], class_names=[PW.CLS.get(x, str(x)) for x in s["classes"]],
        seg_f=[s["f_start"], s["f_end"]], seg_dur_s=s["dur_s"],
        win_f=[int(wf0), int(wf1)],
        win_t=[round(wf0 * FRAME_S, 2), round((wf1 + 1) * FRAME_S, 2)],
        win_az_span=round(float(span), 1),
        win_az_start=round(float(wa[0]), 1), win_az_end=round(float(wa[-1]), 1),
        win_az_mean=round(float(np.degrees(np.arctan2(np.sin(np.radians(wa)).mean(),
                                                      np.cos(np.radians(wa)).mean()))), 1),
        win_el_mean=round(float(we.mean()), 1),
        source_id=f"{c}_s{s['source']}",   # cluster id for cluster-robust aggregation
        room=c.split("_")[1],
    )


def main():
    inv = json.loads(INV.read_text())
    hv = have_clips()
    cand = [s for s in inv["segments"]
            if (s["split"], s["clip"]) in hv and set(s["classes"]) <= CONT
            and s["classes"] and s["dur_s"] >= MIN_DUR]

    # existing 12 (keep byte-identical, and never duplicate their window frames)
    existing = json.loads(P2_OUT.read_text())
    ex_by_tag = {f"{w['clip']}_{w['win_f'][0]}": w for w in existing}

    windows = []
    seen = set()  # (clip, source, win_f0) to avoid exact-duplicate windows
    # seed with the existing 12 first so their tags/frames are locked
    for w in existing:
        key = (w["clip"], w["source"], w["win_f"][0])
        seen.add(key)
        w = dict(w)
        w.setdefault("source_id", f"{w['clip']}_s{w['source']}")
        w.setdefault("room", w["clip"].split("_")[1])
        w["in_seed12"] = True
        windows.append(w)

    for s in cand:
        w = build_window(s)
        key = (w["clip"], w["source"], w["win_f"][0])
        if key in seen:
            continue
        # skip windows heavily overlapping an already-picked window of the same source
        overlap = False
        for pw in windows:
            if pw["clip"] == w["clip"] and pw["source"] == w["source"]:
                a0, a1 = w["win_f"]; b0, b1 = pw["win_f"]
                inter = max(0, min(a1, b1) - max(a0, b0))
                if inter > 0.6 * (a1 - a0):
                    overlap = True
                    break
        if overlap:
            continue
        seen.add(key)
        w["in_seed12"] = False
        windows.append(w)

    C4_OUT.parent.mkdir(parents=True, exist_ok=True)
    C4_OUT.write_text(json.dumps(windows, indent=1))
    P2_OUT.write_text(json.dumps(windows, indent=1))

    # sanity: all 12 existing tags present & unchanged frames
    for tag, w in ex_by_tag.items():
        m = [x for x in windows if f"{x['clip']}_{x['win_f'][0]}" == tag]
        assert m, f"lost existing window {tag}"
        assert m[0]["win_f"] == w["win_f"], f"changed window frames for {tag}"

    nm = sum(w["kind"] == "moving" for w in windows)
    ns = sum(w["kind"] == "static" for w in windows)
    nsrc = len({w["source_id"] for w in windows})
    nroom = len({w["room"] for w in windows})
    print(f"C4 selection: {len(windows)} windows  ({nm} moving, {ns} static)  "
          f"across {nsrc} sources / {nroom} rooms")
    from collections import Counter
    print("per-source window counts:",
          dict(Counter(w["source_id"] for w in windows)))
    print("per-class window counts:",
          dict(Counter(w["class_names"][0] for w in windows)))
    for w in sorted(windows, key=lambda x: (x["source_id"], x["win_f"][0])):
        seed = "*" if w["in_seed12"] else " "
        print(f" {seed}{w['kind']:6s} {w['source_id']:26s} win_t{w['win_t']} "
              f"span{w['win_az_span']:6.1f} az[{w['win_az_start']:6.1f}->{w['win_az_end']:6.1f}]")


if __name__ == "__main__":
    main()
