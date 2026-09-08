"""Chance-level placement reference for the C4 156-window corpus.

Question a reviewer will ask and the paper does not answer: 65-95 deg AzMAE is bad,
but bad *relative to what*?  Three mocap-free-free (i.e. input-free) constant predictors:

  front   : always 0 deg  (the panorama-centre prior See2Sound collapses to)
  best    : the single constant azimuth that MINIMISES corpus AzMAE (an oracle constant;
            no generator may be beaten by it and still be said to place sound)
  uniform : expected AzMAE of an azimuth drawn uniformly on the circle (analytic 90 deg,
            confirmed here by 200 draws)

Per-frame mocap azimuth from STARSS23 metadata_dev at the 100 ms label grid; unweighted
over frames (the paper's table is energy-weighted -- stated as such wherever quoted).
"""
import csv, json, math
from pathlib import Path
import numpy as np

ROOT = Path("<ROOT>/mmhoa/data/starss23/metadata_dev")
WIN = Path(__file__).resolve().parent.parent / "C4_scaleup/results/selected_windows_c4.json"

def wrap(d):
    return (d + 180.0) % 360.0 - 180.0

def per_frame_az(clip, split, src, f0, f1):
    rows = {}
    with open(ROOT / split / f"{clip}.csv") as fh:
        for r in csv.reader(fh):
            if not r: continue
            f, cls, s, az = int(r[0]), int(r[1]), int(r[2]), float(r[3])
            if s == src and f0 <= f <= f1:
                rows.setdefault(f, []).append(az)
    return np.array([np.mean(v) for f, v in sorted(rows.items())], float)

def main():
    wins = json.load(open(WIN))
    az = {}
    for w in wins:
        a = per_frame_az(w["clip"], w["split"], w["source"], w["win_f"][0], w["win_f"][1])
        if len(a): az[w["source_id"] + "|" + str(w["win_f"][0])] = (w["kind"], w["source_id"], a)
    grid = np.arange(-180, 180, 1.0)

    def azmae(const, sel):
        return float(np.mean([np.mean(np.abs(wrap(a - const))) for k, (kind, sid, a) in az.items() if sel(kind)]))

    out = {"n_windows": len(az)}
    for name, sel in (("all", lambda k: True), ("moving", lambda k: k == "moving"), ("static", lambda k: k == "static")):
        curve = [azmae(c, sel) for c in grid]
        i = int(np.argmin(curve))
        rng = np.random.default_rng(0)
        draws = [azmae(float(x), sel) for x in rng.uniform(-180, 180, 200)]
        out[name] = {
            "n": sum(1 for k, (kind, s, a) in az.items() if sel(kind)),
            "front_0deg": round(curve[int(np.where(grid == 0)[0][0])], 2),
            "best_constant_deg": float(grid[i]),
            "best_constant_azmae": round(curve[i], 2),
            "uniform_random_mean": round(float(np.mean(draws)), 2),
            "uniform_random_p5_p95": [round(float(np.percentile(draws, 5)), 2), round(float(np.percentile(draws, 95)), 2)],
        }
        # cluster-robust (per source) version of the best constant
        srcs = {}
        for k, (kind, sid, a) in az.items():
            if sel(kind): srcs.setdefault(sid, []).append(a)
        curve_s = [float(np.mean([np.mean([np.mean(np.abs(wrap(a - c))) for a in v]) for v in srcs.values()])) for c in grid]
        j = int(np.argmin(curve_s))
        out[name]["best_constant_per_source_azmae"] = round(curve_s[j], 2)
        out[name]["n_sources"] = len(srcs)
    print(json.dumps(out, indent=2))
    json.dump(out, open(Path(__file__).resolve().parent / "chance_baseline.json", "w"), indent=2)

main()
