"""How many MOVER windows could the generator arms reach if the class filter were the only thing
in the way?  Counts, does not run anything.

The generator re-steer arms are scored on 15 mover windows / 8 sources. That number is the paper's
single biggest exposure. T2 (2026-08-16) established the arms cannot be *rescored* onto the E4
43-mover pool -- new generator inference would be needed -- and stopped there, out of scope.
This asks the prior question: how large is the population that inference could reach?

Constraints, in the order select_windows.py applies them:
  video-available clip · single-active-source segment · dur >= 5 s · window az-span >= 20
  · (segment span <= SPAN_CAP=60, the ViSAGe fixed-yaw 110-FoV crop constraint)
  · class in CONT={5,8,9} (domestic/music/instrument)   <-- the filter in question
"""
import json, os, sys
from collections import Counter
from pathlib import Path

INV = json.load(open("V1b_starss23/results/single_source_inventory.json"))["segments"]
VIDEO = Path("<ROOT>/mmhoa/data/starss23/video_dev")
CONT = {5, 8, 9}
CLS = {0:"female speech",1:"male speech",2:"clapping",3:"telephone",4:"laughter",5:"domestic",
       6:"walk/footsteps",7:"door",8:"music",9:"instrument",10:"water tap",11:"bell",12:"knock"}

have = set()
for sp in sorted(os.listdir(VIDEO)):
    d = VIDEO / sp
    if d.is_dir():
        for f in os.listdir(d):
            if f.endswith(".mp4"):
                have.add((sp, f[:-4]))

def rows(span_min, dur_min=5.0, span_cap=None, classes=None):
    out = []
    for s in INV:
        if (s["split"], s["clip"]) not in have: continue
        if s["dur_s"] < dur_min: continue
        if s["az_span"] < span_min: continue
        if span_cap is not None and s["az_span"] > span_cap: continue
        if classes is not None and not (set(s["classes"]) & classes): continue
        out.append(s)
    return out

def report(tag, segs):
    src = {(s["clip"], s["source"]) for s in segs}
    room = {s["clip"].split("_")[1] for s in segs}
    cc = Counter(CLS.get(c, c) for s in segs for c in s["classes"])
    print(f"{tag:52s} seg {len(segs):4d} | src {len(src):3d} | room {len(room):2d} | {dict(cc)}")

print(f"video-available clips: {len(have)}\n")
print("--- segment-level ceiling (a segment can yield >=1 five-second window) ---")
for span in (20, 30, 45):
    report(f"span>={span}, CONT only (what the arms used)", rows(span, classes=CONT))
    report(f"span>={span}, ALL classes", rows(span))
    report(f"span>={span}, ALL classes, span<=60 (ViSAGe crop)", rows(span, span_cap=60))
    print()
print("--- what the class filter alone costs, span>=20, span<=60 ---")
a = rows(20, span_cap=60, classes=CONT); b = rows(20, span_cap=60)
extra = [s for s in b if s not in a]
report("reachable now (CONT)", a)
report("reachable if class filter dropped", b)
report("THE GAIN", extra)
