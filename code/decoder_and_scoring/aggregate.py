"""Aggregate per-window results into results/aggregate.json + a printed table.

Headline question (Week-3 gate): does raw ViSAGe FAIL to track the source on real,
tracker-independent mocap GT (low/neg r, wrong span) -- and does re-steer fix it?
"""
from __future__ import annotations
import glob, json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")


def _mean(xs):
    xs = [x for x in xs if x is not None and np.isfinite(x)]
    return round(float(np.mean(xs)), 3) if xs else None


def _median(xs):
    xs = [x for x in xs if x is not None and np.isfinite(x)]
    return round(float(np.median(xs)), 3) if xs else None


def main():
    segs = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(RES, "seg_*.json")))]
    moving = [s for s in segs if s["kind"] == "moving"]
    print(f"{len(segs)} windows ({len(moving)} moving, {len(segs)-len(moving)} static)\n")

    hdr = f"{'tag':30s} {'kind':6s} {'span':>5s} | {'rawR':>6s} {'rawMAE':>6s} {'rawSpan':>7s} | " \
          f"{'predR':>6s} {'predMAE':>7s} | {'oracR':>6s} {'oracMAE':>7s} | {'sam2hit':>7s}"
    print(hdr); print("-" * len(hdr))
    rows = []
    for s in segs:
        sc = s["scores"]
        raw = sc.get("raw_visage_sam2", {})
        pred = sc.get("resteer_pred", {})
        orac = sc.get("resteer_oracle", {})
        print(f"{s['tag']:30s} {s['kind']:6s} {s['win_az_span']:5.0f} | "
              f"{raw.get('r',0):+6.2f} {raw.get('azmae_hi',0):6.1f} {raw.get('est_span',0):7.1f} | "
              f"{pred.get('r',0):+6.2f} {pred.get('azmae_hi',0):7.1f} | "
              f"{orac.get('r',0):+6.2f} {orac.get('azmae_hi',0):7.1f} | "
              f"{s.get('sam2_n_hit',0)}/{s.get('sam2_n',0):>3}")
        rows.append(s)

    def agg(subset, key, field):
        return dict(mean=_mean([r["scores"].get(key, {}).get(field) for r in subset]),
                    median=_median([r["scores"].get(key, {}).get(field) for r in subset]))

    out = {}
    for name, subset in (("all", segs), ("moving", moving),
                         ("static", [s for s in segs if s["kind"] == "static"])):
        out[name] = dict(
            n=len(subset),
            raw_visage_r=agg(subset, "raw_visage_sam2", "r"),
            raw_visage_azmae=agg(subset, "raw_visage_sam2", "azmae_hi"),
            raw_visage_span=agg(subset, "raw_visage_sam2", "est_span"),
            raw_visage_spancomp=agg(subset, "raw_visage_sam2", "span_comp"),
            raw_visage_mocapcond_r=agg(subset, "raw_visage_mocap", "r"),
            pred_r=agg(subset, "resteer_pred", "r"),
            pred_azmae=agg(subset, "resteer_pred", "azmae_hi"),
            oracle_r=agg(subset, "resteer_oracle", "r"),
            oracle_azmae=agg(subset, "resteer_oracle", "azmae_hi"),
        )
    json.dump(dict(n_windows=len(segs), aggregate=out, segments=segs),
              open(os.path.join(RES, "aggregate.json"), "w"), indent=1)
    print("\nAGGREGATE (moving):")
    print(json.dumps(out["moving"], indent=1))
    print("\nwrote results/aggregate.json")


if __name__ == "__main__":
    main()
