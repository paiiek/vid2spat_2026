"""Select STARSS23 segments + the best 5s ViSAGe window inside each.

ViSAGe hard-caps the source at max_source_length=20 CLIP frames @4fps = 5.0 s, so every
window is <=5 s. STARSS23 sources move slowly, so for MOVING segments we scan for the 5 s
sub-window with the largest azimuth excursion (most "teeth" for the trajectory test); for
STATIC controls we take a centered 5 s window.

Output: results/selected_windows.json -- a list of window dicts consumed by run_segment.py.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np

INV = Path("<ROOT>/mmhoa/icassp2027/spike_week12/V1b_starss23/results/single_source_inventory.json")
META = Path("<ROOT>/mmhoa/data/starss23/metadata_dev")
OUT = Path("<ROOT>/mmhoa/icassp2027/spike_week12/V1b_phase2/results/selected_windows.json")
VIDEO = Path("<ROOT>/mmhoa/data/starss23/video_dev")
FRAME_S = 0.1
WIN_S = 5.0
WIN_F = int(round(WIN_S / FRAME_S))  # 50 frames
CLS = {0: "Fspeech", 1: "Mspeech", 2: "clap", 3: "phone", 4: "laugh", 5: "domestic",
       6: "footsteps", 7: "door", 8: "music", 9: "instrument", 10: "watertap", 11: "bell", 12: "knock"}


def seg_az(clip, split, f0, f1):
    """mocap az (deg) per frame across [f0,f1] for the single active source."""
    import csv
    rows = {}
    with open(META / split / f"{clip}.csv") as f:
        for r in csv.reader(f):
            fr = int(r[0])
            if f0 <= fr <= f1:
                rows.setdefault(fr, (float(r[3]), float(r[4])))
    az = []; el = []; last = (0.0, 0.0)
    for fr in range(f0, f1 + 1):
        last = rows.get(fr, last)
        az.append(last[0]); el.append(last[1])
    return np.array(az), np.array(el)


SPAN_CAP = 60.0  # a fixed-yaw rectilinear crop (hfov~110) keeps a source in frame only
                 # while |az - yaw| stays < ~55; cap the window excursion so SAM2/ViSAGe
                 # always see the source. Still >> the 4-clip spike's 27-53 span.


def best_window(az, f0):
    """Return (win_f0, win_f1, span): 5s sub-window with the LARGEST az excursion that is
    still <= SPAN_CAP (source stays inside a fixed FoV). If every sub-window exceeds the
    cap (very fast source), fall back to the least-excursion one."""
    n = len(az)
    u = np.degrees(np.unwrap(np.radians(az)))
    if n <= WIN_F:
        return f0, f0 + n - 1, float(u.max() - u.min())
    under = (-1, -1.0)   # best span <= cap
    over = (0, 1e9)      # smallest span (fallback)
    for s in range(0, n - WIN_F):
        span = float(u[s:s + WIN_F].max() - u[s:s + WIN_F].min())
        if span <= SPAN_CAP and span > under[1]:
            under = (s, span)
        if span < over[1]:
            over = (s, span)
    s, span = under if under[0] >= 0 else over
    return f0 + s, f0 + s + WIN_F - 1, span


def has_video(clip, split):
    return (VIDEO / split / f"{clip}.mp4").exists() or (VIDEO / split / f"{clip}.wav").exists()


def main():
    inv = json.loads(INV.read_text())
    segs = inv["segments"]
    cont = {5, 8, 9}  # continuous-dominant

    # MOVING continuous-dominant, span>=30, dur>=5, spread across clips
    moving = [s for s in segs if set(s["classes"]) <= cont and s["classes"]
              and s["az_span"] >= 30 and s["dur_s"] >= 5]
    moving.sort(key=lambda s: -s["dur_s"])
    # STATIC continuous-dominant controls
    static = [s for s in segs if set(s["classes"]) <= cont and s["classes"]
              and s["az_span"] <= 4 and s["dur_s"] >= 8]
    static.sort(key=lambda s: -s["dur_s"])

    picked = []
    seen_clip = {}

    def add(s, kind, cap_per_clip=2):
        c = s["clip"]
        if seen_clip.get(c, 0) >= cap_per_clip:
            return
        az, el = seg_az(c, s["split"], s["f_start"], s["f_end"])
        wf0, wf1, span = best_window(az, s["f_start"])
        # recompute window az/el stats
        wa, we = seg_az(c, s["split"], wf0, wf1)
        wu = np.degrees(np.unwrap(np.radians(wa)))
        picked.append(dict(
            clip=c, split=s["split"], source=s["source"], kind=kind,
            classes=s["classes"], class_names=[CLS.get(x, str(x)) for x in s["classes"]],
            seg_f=[s["f_start"], s["f_end"]], seg_dur_s=s["dur_s"],
            win_f=[int(wf0), int(wf1)], win_t=[round(wf0 * FRAME_S, 2), round((wf1 + 1) * FRAME_S, 2)],
            win_az_span=round(float(span), 1),
            win_az_start=round(float(wa[0]), 1), win_az_end=round(float(wa[-1]), 1),
            win_az_mean=round(float(np.degrees(np.arctan2(np.sin(np.radians(wa)).mean(),
                                                          np.cos(np.radians(wa)).mean()))), 1),
            win_el_mean=round(float(we.mean()), 1),
        ))
        seen_clip[c] = seen_clip.get(c, 0) + 1

    for s in moving:
        if len([p for p in picked if p["kind"] == "moving"]) >= 8:
            break
        add(s, "moving")
    for s in static:
        if len([p for p in picked if p["kind"] == "static"]) >= 4:
            break
        add(s, "static", cap_per_clip=1)

    OUT.write_text(json.dumps(picked, indent=1))
    print(f"selected {len(picked)} windows "
          f"({sum(p['kind']=='moving' for p in picked)} moving, "
          f"{sum(p['kind']=='static' for p in picked)} static)")
    for p in picked:
        print(f"  {p['kind']:6s} {p['clip']:22s} {p['split']:14s} src{p['source']} "
              f"{'+'.join(p['class_names']):12s} win_t{p['win_t']} span{p['win_az_span']:5.1f} "
              f"az[{p['win_az_start']:6.1f}->{p['win_az_end']:6.1f}] elμ{p['win_el_mean']:5.1f}")


if __name__ == "__main__":
    main()
