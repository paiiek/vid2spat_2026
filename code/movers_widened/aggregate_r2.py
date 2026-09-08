"""R2 aggregation: the widened mover set, stratified exactly as pre-registered
(R2_PREREG_2026-08-24.md). Reads the existing per-window score files; runs nothing.

Primary set  : movers (window az-span >= 20) with span <= 60  (ViSAGe crop-feasible)
Secondary set: movers with span > 60 (OmniAudio-only in principle)
Strata       : cont (the paper's continuous-dominant 15) vs intermittent (new)

Every arm is reported against its own stratum's real-FOA decoder floor, never the pooled 13.7.
Cluster-robust column = median over per-source medians (source_id), the nesting the C4 note
requires.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
LANE = Path("<ROOT>/mmhoa/icassp2027/spike_week12")
V1B, V1C = LANE / "V1b_phase2/results", LANE / "V1c_omniaudio/results"
CHANCE_MOVERS = 66.6   # R1_chance/R1_VERDICT.md, best constant azimuth on movers

ARMS = [("ViSAGe raw", V1B, "raw_visage_sam2"), ("ViSAGe pred", V1B, "resteer_pred"),
        ("ViSAGe oracle", V1B, "resteer_oracle"), ("Omni raw(best)", V1C, "raw_best"),
        ("Omni pred", V1C, "resteer_pred"), ("Omni oracle", V1C, "resteer_oracle")]


def med(v):
    return float(np.median(v)) if len(v) else float("nan")


def clustered(pairs):
    """pairs: (source_id, value) -> median over per-source medians."""
    d = {}
    for s, v in pairs:
        d.setdefault(s, []).append(v)
    return med([med(v) for v in d.values()])


def main():
    W = json.load(open(HERE / "selected_movers_allclass.json"))["windows"]
    mv = [w for w in W if w["win_az_span"] >= 20]
    sets = (("PRIMARY  (span<=60)", [w for w in mv if w["win_az_span"] <= 60]),
            ("SECONDARY(span> 60)", [w for w in mv if w["win_az_span"] > 60]))
    out = {}
    for sname, S in sets:
        print(f"\n===== {sname}  n={len(S)} "
              f"(cont {sum(w['cont'] for w in S)} / int {sum(not w['cont'] for w in S)}) =====")
        print(f"{'arm':16s} {'stratum':13s} {'n':>3s} {'AzMAE med':>10s} {'clustered':>10s} "
              f"{'>chance?':>9s}")
        for label, root, key in ARMS:
            for stname, sel in (("cont", lambda w: w["cont"]), ("intermittent", lambda w: not w["cont"])):
                vals, pairs = [], []
                for w in S:
                    if not sel(w):
                        continue
                    p = root / f"seg_{w['tag']}.json"
                    if not p.exists():
                        continue
                    sc = json.load(open(p))["scores"].get(key)
                    if not sc:
                        continue
                    vals.append(sc["azmae_ew"]); pairs.append((w["source_id"], sc["azmae_ew"]))
                m = med(vals)
                flag = "" if not vals else ("BEATS" if m < CHANCE_MOVERS else "no")
                print(f"{label:16s} {stname:13s} {len(vals):3d} {m:10.2f} {clustered(pairs):10.2f} {flag:>9s}")
                out[f"{sname}|{label}|{stname}"] = dict(n=len(vals), med=None if np.isnan(m) else round(m, 2))
        for stname, sel in (("cont", lambda w: w["cont"]), ("intermittent", lambda w: not w["cont"])):
            f = [w["real"]["azmae_ew"] for w in S if sel(w) and w["real"]]
            print(f"{'REAL FOA floor':16s} {stname:13s} {len(f):3d} {med(f):10.2f}")
            out[f"{sname}|floor|{stname}"] = dict(n=len(f), med=round(med(f), 2) if f else None)
    json.dump(out, open(HERE / "r2_aggregate.json", "w"), indent=1)
    print(f"\nchance constant (movers) = {CHANCE_MOVERS}deg; floors above are the instrument's own limit.")


if __name__ == "__main__":
    main()
