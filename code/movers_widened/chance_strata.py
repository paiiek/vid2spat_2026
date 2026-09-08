"""Stratum-specific chance constants for the R2 strata, computed exactly as R1_chance does
(per-frame mocap az, unweighted, best single constant on the stratum = an oracle constant).

Registered analysis needs this: the pre-registration fixes that every arm is read against its
own stratum's floor; the same must hold for the chance bar, since the strata differ in azimuth
distribution as well as in decoder difficulty. The pooled 66.6 deg is NOT the right bar for a
sub-population.
"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "R1_chance"))
from chance_baseline import per_frame_az, wrap  # noqa: E402

W = json.load(open(Path(__file__).resolve().parent / "selected_movers_allclass.json"))["windows"]
mv = [w for w in W if w["win_az_span"] >= 20]
grid = np.arange(-180, 180, 1.0)

def bar(S):
    A = [per_frame_az(w["clip"], w["split"], w["source"], w["win_f"][0], w["win_f"][1]) for w in S]
    A = [a for a in A if len(a)]
    if not A:
        return float("nan"), float("nan")
    curve = [float(np.mean([np.mean(np.abs(wrap(a - c))) for a in A])) for c in grid]
    i = int(np.argmin(curve))
    return float(grid[i]), curve[i]

out = {}
for sname, S in (("PRIMARY(<=60)", [w for w in mv if w["win_az_span"] <= 60]),
                 ("SECONDARY(>60)", [w for w in mv if w["win_az_span"] > 60]),
                 ("ALL movers", mv)):
    for st, sel in (("cont", lambda w: w["cont"]), ("intermittent", lambda w: not w["cont"]), ("both", lambda w: True)):
        sub = [w for w in S if sel(w)]
        c, v = bar(sub)
        print(f"{sname:16s} {st:13s} n={len(sub):3d}  best const {c:7.1f} deg -> AzMAE {v:6.2f}")
        out[f"{sname}|{st}"] = dict(n=len(sub), const=c, azmae=None if np.isnan(v) else round(v, 2))
json.dump(out, open(Path(__file__).resolve().parent / "chance_strata.json", "w"), indent=1)
