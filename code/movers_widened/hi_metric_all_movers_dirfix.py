"""All crop-feasible movers scored by BOTH generators, aggregated with Table 1's metric (azmae_hi:
mean |az error| over frames with energy >= the window median), from the same seg_*.json files
C4_scaleup/aggregate_c4.py reads. Written 2026-09-07 after finding that aggregate_r2.py reads
azmae_ew (fully energy-weighted) instead, which is why R2's cont stratum (88.6/16.3, 76.4/13.0)
never matched Table 1 (90.7/15.6, 70.2/13.4) on the identical 15 windows. Runs nothing; reads only.
Output: hi_metric_all_movers.json. Chance bar: best single constant azimuth over the same windows,
per-frame unweighted, as in chance_strata.py."""
import json, os, random, statistics as st, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
LANE = Path("<ROOT>/mmhoa/icassp2027/spike_week12")
V1B, V1C = LANE / "V1b_phase2_dirfix/results", LANE / "V1c_omniaudio/results"
sys.path.insert(0, str(HERE.parent / "R1_chance"))
W = json.load(open(HERE / "selected_movers_allclass.json"))["windows"]
rows = []
for w in W:
    v, o = V1B / f"seg_{w['tag']}.json", V1C / f"seg_{w['tag']}.json"
    if not (v.exists() and o.exists()):
        continue
    sv, so = json.load(open(v))["scores"], json.load(open(o))["scores"]
    rows.append(dict(tag=w["tag"], cls=w["class_names"][0], cont=w["cont"], span=w["win_az_span"],
                     source_id=w["source_id"], room=w["room"], clip=w["clip"], split=w["split"],
                     source=w["source"], win_f=w["win_f"],
                     visage_raw=sv["raw_visage_sam2"]["azmae_hi"], visage_pred=sv["resteer_pred"]["azmae_hi"],
                     visage_orac=sv["resteer_oracle"]["azmae_hi"], omni_raw=so["raw_best"]["azmae_hi"],
                     omni_pred=so["resteer_pred"]["azmae_hi"], omni_orac=so["resteer_oracle"]["azmae_hi"]))
random.seed(0)
def boot(vals, B=5000):
    ms = sorted(st.mean(random.choices(vals, k=len(vals))) for _ in range(B))
    return [round(ms[int(.025 * B)], 2), round(ms[int(.975 * B)], 2)]
def per_source(k):
    d = {}
    for r in rows: d.setdefault(r["source_id"], []).append(r[k])
    return [st.mean(v) for v in d.values()]
out = dict(n_windows=len(rows), n_sources=len({r["source_id"] for r in rows}), n_rooms=len({r["room"] for r in rows}),
           n_cont=sum(r["cont"] for r in rows), classes={c: sum(r["cls"] == c for r in rows) for c in {r["cls"] for r in rows}},
           metric="azmae_hi (Table 1)", fields={})
for k in ["visage_raw", "visage_pred", "visage_orac", "omni_raw", "omni_pred", "omni_orac"]:
    v = [r[k] for r in rows]
    out["fields"][k] = dict(mean=round(st.mean(v), 2), ci95=boot(v), median=round(st.median(v), 2),
                            per_source_mean=round(st.mean(per_source(k)), 2))
out["raw_gt_pred"] = dict(visage=sum(r["visage_raw"] > r["visage_pred"] for r in rows),
                          omni=sum(r["omni_raw"] > r["omni_pred"] for r in rows))
try:
    from chance_baseline import per_frame_az, wrap  # noqa
    import numpy as np
    A = np.concatenate([np.asarray(per_frame_az(r["clip"], r["split"], r["source"], r["win_f"][0], r["win_f"][1]), float) for r in rows])
    best = min(((float(np.mean(np.abs(wrap(A - c)))), c) for c in range(-180, 180)))
    out["chance"] = dict(const=best[1], azmae=round(best[0], 2), note="per-frame unweighted, best constant over these windows")
except Exception as e:
    out["chance"] = dict(error=str(e))
out["rows"] = rows
json.dump(out, open(HERE / "hi_metric_all_movers_dirfix.json", "w"), indent=1)
print({k: v for k, v in out.items() if k != "rows"})
