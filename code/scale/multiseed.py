"""C4 multi-seed extension: confirm the raw-placement failure is not seed variance AT SCALE.

Extends V1d (5 seeds x 6 segs) with a broader subset drawn from the C4 scaled selection. For a
~12-window subset spanning moving+static and multiple sources, regenerate raw FOA for seeds
{0,1,2} (seed 0 reused from the on-disk V1b/V1c outputs) for BOTH generators, score raw
high-energy AzMAE per seed (OmniAudio = per-seed best of the two channel orderings, as in V1c),
and report per-window and aggregate mean+/-std over seeds.

Depends on the main C4 batch having produced crops/tracks (ViSAGe) and equirect clips (OmniAudio)
for the subset tags. Run AFTER run_visage_batch / run_omni_batch complete.

Usage:  python3 multiseed.py --gen [--seeds 0,1,2]   # generate seeds>=1 for both models
        python3 multiseed.py --score                 # score all seeds -> results/multiseed_c4.json
"""
from __future__ import annotations
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SPK = "<ROOT>/mmhoa/icassp2027/spike_week12"
PHASE2 = os.path.join(SPK, "V1b_phase2")
V1C = os.path.join(SPK, "V1c_omniaudio")
sys.path.insert(0, PHASE2)
from scoring import score_foa, load_gt_window  # noqa: E402

VISAGE_DIR = "<ROOT>/mmhoa/vid2spatial_v2/test/week12_spike"
VISAGE_PY = os.path.join(VISAGE_DIR, ".venv_visage", "bin", "python")
VISAGE_RUN = os.path.join(VISAGE_DIR, "visage", "run_visage_foa.py")
VISAGE_HF = os.path.join(VISAGE_DIR, "visage", "hf_home")
OMNI_CODE = os.path.join(V1C, "code", "OmniAudio")
OMNI_PY = os.path.join(V1C, ".venv_omniaudio", "bin", "python")
OMNI_HF = os.path.join(V1C, "hf_home")
FFPATH = "<ROOT>/miniforge3/bin"

WINDOWS = os.path.join(HERE, "results", "selected_windows_c4.json")
FOA_V = os.path.join(HERE, "multiseed", "foa_visage")
FOA_O = os.path.join(HERE, "multiseed", "foa_omni")
SUBSET = os.path.join(HERE, "multiseed", "subset.json")
REORDER = {"wxyz": [0, 2, 3, 1], "acn": [0, 1, 2, 3]}
DEFAULT_SEEDS = [0, 1, 2]
KEEP = ("azmae_hi", "r", "span_comp", "est_span", "gt_span")


def build_subset(target_moving=6, target_static=6):
    wins = json.load(open(WINDOWS))
    # only tags whose ViSAGe crop+track and OmniAudio clip exist (main batch done)
    def ready(w):
        tag = f"{w['clip']}_{w['win_f'][0]}"
        return (os.path.exists(os.path.join(PHASE2, "crops", f"{tag}.mp4"))
                and os.path.exists(os.path.join(PHASE2, "tracks", f"{tag}.sam2.track.json"))
                and os.path.exists(os.path.join(V1C, "clips", f"{tag}.mp4")))
    wins = [w for w in wins if ready(w)]
    movers = [w for w in wins if w["kind"] == "moving"]
    statics = [w for w in wins if w["kind"] == "static"]
    # diversify by source: at most 1-2 per source, prefer seed-12 members first
    def diversify(lst, k, cap=2):
        lst = sorted(lst, key=lambda w: (not w.get("in_seed12", False), w.get("source_id", "")))
        seen = {}; out = []
        for w in lst:
            sid = w.get("source_id", w["clip"])
            if seen.get(sid, 0) >= cap:
                continue
            seen[sid] = seen.get(sid, 0) + 1
            out.append(w)
            if len(out) >= k:
                break
        return out
    sub = diversify(movers, target_moving) + diversify(statics, target_static)
    out = [dict(tag=f"{w['clip']}_{w['win_f'][0]}", kind=w["kind"],
                dur=round(w["win_t"][1] - w["win_t"][0], 3),
                source_id=w.get("source_id"), class_names=w["class_names"]) for w in sub]
    os.makedirs(os.path.dirname(SUBSET), exist_ok=True)
    json.dump(out, open(SUBSET, "w"), indent=1)
    print(f"subset: {len(out)} windows ({sum(s['kind']=='moving' for s in out)} moving, "
          f"{sum(s['kind']=='static' for s in out)} static), "
          f"{len({s['source_id'] for s in out})} sources")
    return out


def gen_visage(sub, seed, gpu):
    os.makedirs(FOA_V, exist_ok=True)
    for s in sub:
        tag = s["tag"]
        out = os.path.join(FOA_V, f"{tag}.seed{seed}.foa.wav")
        if os.path.exists(out):
            print(f"skip visage {tag} seed{seed}"); continue
        crop = os.path.join(PHASE2, "crops", f"{tag}.mp4")
        track = os.path.join(PHASE2, "tracks", f"{tag}.sam2.track.json")
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), HF_HOME=VISAGE_HF)
        cmd = [VISAGE_PY, VISAGE_RUN, "--video", crop, "--out", out, "--track", track,
               "--energy", "moving", "--start-sec", "0", "--dur", f"{s['dur']:.3f}", "--seed", str(seed)]
        t = time.time()
        r = subprocess.run(cmd, cwd=VISAGE_DIR, env=env, capture_output=True, text=True)
        ok = r.returncode == 0 and os.path.exists(out)
        print(f"[visage {tag} seed{seed} gpu{gpu}] {'OK' if ok else 'FAIL'} {time.time()-t:.0f}s")
        if not ok:
            print(r.stderr[-800:])


def gen_omni(sub, seed, gpu):
    os.makedirs(FOA_O, exist_ok=True)
    for s in sub:
        tag = s["tag"]
        dst = os.path.join(FOA_O, f"{tag}.seed{seed}.flac")
        if os.path.exists(dst):
            print(f"skip omni {tag} seed{seed}"); continue
        clip = os.path.join(V1C, "clips", f"{tag}.mp4")
        work = os.path.join(FOA_O, f"work_{tag}_seed{seed}")
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), HF_HOME=OMNI_HF,
                   OMNI_SEED=str(seed), PATH=f"{FFPATH}:{os.environ.get('PATH','')}")
        cmd = [OMNI_PY, "inference.py", "--base-dir", clip, "--infer-type", "v2a",
               "--model-config", "configs/v2a_foa.json", "--dirname", work, "--mode", "eqfov"]
        t = time.time()
        r = subprocess.run(cmd, cwd=OMNI_CODE, env=env, capture_output=True, text=True)
        src = os.path.join(work, f"{tag}.flac")
        ok = r.returncode == 0 and os.path.exists(src)
        if ok:
            shutil.copy(src, dst); shutil.rmtree(work, ignore_errors=True)
        print(f"[omni {tag} seed{seed} gpu{gpu}] {'OK' if ok else 'FAIL'} {time.time()-t:.0f}s")
        if not ok:
            print(r.stderr[-800:])


def _score_visage(tag, seed, gt_az, gt_el, t0):
    foa = (os.path.join(PHASE2, "foa", f"{tag}.visage_sam2.foa.wav") if seed == 0
           else os.path.join(FOA_V, f"{tag}.seed{seed}.foa.wav"))
    if not os.path.exists(foa):
        return None
    return score_foa(foa, gt_az, gt_el, t0, f"v{seed}", raw_frame=True)["azmae_hi"]


def _score_omni(tag, seed, gt_az, gt_el, t0):
    import soundfile as sf
    flac = (os.path.join(V1C, "omniaudio_out", f"{tag}.flac") if seed == 0
            else os.path.join(FOA_O, f"{tag}.seed{seed}.flac"))
    if not os.path.exists(flac):
        return None
    a, sr = sf.read(flac, always_2d=True)
    n = int(round(5.0 * sr)); a = a[:n].astype(np.float64)
    best = None
    tmp = os.path.join(FOA_O, f"_tmp_{tag}_{seed}.wav")
    for hyp, idx in REORDER.items():
        sf.write(tmp, a[:, idx], sr)
        v = score_foa(tmp, gt_az, gt_el, t0, f"o{seed}{hyp}", raw_frame=True)["azmae_hi"]
        best = v if best is None else min(best, v)
    if os.path.exists(tmp):
        os.remove(tmp)
    return best


def score(seeds):
    sub = json.load(open(SUBSET))
    wins = {f"{w['clip']}_{w['win_f'][0]}": w for w in json.load(open(WINDOWS))}
    out = {"seeds": seeds, "visage": {}, "omni": {}}
    for s in sub:
        tag = s["tag"]; w = wins[tag]
        gt_az, gt_el = load_gt_window(w["clip"], w["split"], w["win_f"][0], w["win_f"][1])
        t0 = w["win_t"][0]
        for model, fn in (("visage", _score_visage), ("omni", _score_omni)):
            vals = {sd: fn(tag, sd, gt_az, gt_el, t0) for sd in seeds}
            vv = [v for v in vals.values() if v is not None]
            out[model][tag] = dict(kind=s["kind"], source_id=s.get("source_id"),
                                   class_names=s["class_names"], per_seed=vals,
                                   mean=round(float(np.mean(vv)), 2) if vv else None,
                                   std=round(float(np.std(vv, ddof=1)), 2) if len(vv) > 1 else None,
                                   min=round(float(np.min(vv)), 2) if vv else None,
                                   max=round(float(np.max(vv)), 2) if vv else None,
                                   n_seed=len(vv))
    # aggregate: pooled mean+/-std of per-window seed-means, by kind
    agg = {}
    for model in ("visage", "omni"):
        agg[model] = {}
        for kind in ("moving", "static"):
            wm = [d["mean"] for d in out[model].values() if d["kind"] == kind and d["mean"] is not None]
            # also pooled all runs (window x seed) to show every run fails
            allruns = [v for d in out[model].values() if d["kind"] == kind
                       for v in d["per_seed"].values() if v is not None]
            agg[model][kind] = dict(
                n_win=len(wm), win_mean=round(float(np.mean(wm)), 2) if wm else None,
                win_std=round(float(np.std(wm, ddof=1)), 2) if len(wm) > 1 else None,
                n_runs=len(allruns), run_min=round(float(np.min(allruns)), 2) if allruns else None,
                run_max=round(float(np.max(allruns)), 2) if allruns else None)
    out["aggregate"] = agg
    json.dump(out, open(os.path.join(HERE, "results", "multiseed_c4.json"), "w"), indent=1)
    print("\n=== C4 multi-seed raw AzMAE (mean+/-std over seeds) ===")
    for model in ("visage", "omni"):
        for kind in ("moving", "static"):
            a = agg[model][kind]
            print(f"  {model:7s} {kind:7s} n_win={a['n_win']:2d} win_mean={a['win_mean']}+/-{a['win_std']}"
                  f"  (all {a['n_runs']} runs in [{a['run_min']}, {a['run_max']}])")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", action="store_true")
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--build-subset", action="store_true")
    ap.add_argument("--model", choices=["visage", "omni", "both"], default="both")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--seeds", default=",".join(map(str, DEFAULT_SEEDS)))
    args = ap.parse_args()
    seeds = [int(x) for x in args.seeds.split(",") if x != ""]
    if args.build_subset or not os.path.exists(SUBSET):
        build_subset()
    if args.gen:
        sub = json.load(open(SUBSET))
        gseeds = [s for s in seeds if s != 0]  # seed 0 reused from disk
        if args.model in ("visage", "both"):
            for sd in gseeds:
                gen_visage(sub, sd, args.gpu)
        if args.model in ("omni", "both"):
            for sd in gseeds:
                gen_omni(sub, sd, args.gpu)
    if args.score:
        score(seeds)


if __name__ == "__main__":
    main()
