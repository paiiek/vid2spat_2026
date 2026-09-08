"""M2 — does a magnitude metric on the DIRECTIONAL channels rank the two generators
opposite to placement? Paired per-segment comparison with a clip-clustered bootstrap CI.

Source: A_diagnosis/results/diagnosis.json, `vs_gt`, condition `raw` (each model's own output
vs the real STARSS23 GT), n=10 segments per model, same segments for both models.
"""
from __future__ import annotations
import json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
D = json.load(open(os.path.join(HERE, "..", "A_diagnosis", "results", "diagnosis.json")))
V = D["vs_gt"]
METRICS = ["doa_err", "dir3_mrstft", "full4_mrstft", "omni_mrstft", "omni_logmel"]
RNG = np.random.default_rng(0)
B = 20000


def main():
    by = {}
    for r in V:
        by.setdefault(r["model"], {})[r["tag"]] = r
    models = sorted(by)
    tags = sorted(set(by[models[0]]) & set(by[models[1]]))
    print("models", models, "paired tags", len(tags))
    clips = [by[models[0]][t]["clip"] for t in tags]
    uclip = sorted(set(clips))
    out = dict(models=models, n_paired=len(tags), n_clips=len(uclip), tags=tags, metrics={})
    for m in METRICS:
        a = np.array([by[models[0]][t]["raw"][m] for t in tags])
        b = np.array([by[models[1]][t]["raw"][m] for t in tags])
        d = a - b                                    # models[0] - models[1]
        # clip-clustered bootstrap: resample clips with replacement
        idx_by_clip = {c: [i for i, cc in enumerate(clips) if cc == c] for c in uclip}
        boots = np.empty(B)
        for k in range(B):
            pick = RNG.choice(len(uclip), len(uclip), replace=True)
            ii = np.concatenate([idx_by_clip[uclip[j]] for j in pick])
            boots[k] = d[ii].mean()
        lo, hi = np.percentile(boots, [2.5, 97.5])
        # per-clip means then mean (the clustered point estimate)
        cm = np.array([d[idx_by_clip[c]].mean() for c in uclip])
        out["metrics"][m] = dict(
            mean_model0=round(float(a.mean()), 4), mean_model1=round(float(b.mean()), 4),
            paired_diff_mean=round(float(d.mean()), 4),
            clustered_diff_mean=round(float(cm.mean()), 4),
            ci95_clustered=[round(float(lo), 4), round(float(hi), 4)],
            separates=bool(lo > 0 or hi < 0),
            n_seg_model0_better=int((d < 0).sum()),
            rel_diff_pct=round(float(100 * d.mean() / b.mean()), 2),
            per_tag_diff={t: round(float(x), 4) for t, x in zip(tags, d)},
        )
        print(f"{m:14s} {models[0]}={a.mean():.4f} {models[1]}={b.mean():.4f} "
              f"diff={d.mean():+.4f} CI95[{lo:+.4f},{hi:+.4f}] "
              f"{'SEPARATES' if out['metrics'][m]['separates'] else 'not separable'} "
              f"({(d<0).sum()}/{len(d)} segs favour {models[0]})")
    json.dump(out, open(os.path.join(HERE, "m2_dir_metric_inversion.json"), "w"), indent=2)
    print("wrote m2_dir_metric_inversion.json")


if __name__ == "__main__":
    main()
