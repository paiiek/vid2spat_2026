"""Per-window V1b Phase-2 pipeline (de-circularised, real STARSS23 mocap GT).

For one selected window:
  1. render fixed-yaw FoV crop of the equirect clip           (crop_render)
  2. SAM2 vision-only track of the source in the crop -> world az/el   (track_sam2)
     + geometry-only mocap-projected track (oracle / robustness conditioning)
  3. raw ViSAGe on the crop, energy map from the SAM2 track   (shell -> .venv_visage)
     (+ optional: raw ViSAGe under the exactly-correct mocap energy map)
  4. predicted re-steer = re-encode ViSAGe W along the SAM2 world DoA
     oracle    re-steer = re-encode ViSAGe W along the mocap world DoA
  5. score raw / predicted / oracle FOA vs mocap GT (energy-weighted); r is the headline.

Everything except step 3 runs in the system python; step 3 shells out to the ViSAGe venv.
Results -> results/seg_<tag>.json ; figure -> figs/<tag>.png .
"""
from __future__ import annotations
import argparse
import json
import os
import subprocess
import sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import crop_render as CR       # noqa: E402
import track_sam2 as TS        # noqa: E402
import resteer_world as RW     # noqa: E402
from scoring import score_foa, load_gt_window, doa_with_energy  # noqa: E402

VISAGE_DIR = "<ROOT>/mmhoa/vid2spatial_v2/test/week12_spike"
VISAGE_PY = os.path.join(VISAGE_DIR, ".venv_visage", "bin", "python")
VISAGE_RUN = os.path.join(VISAGE_DIR, "visage", "run_visage_foa.py")


def run_visage(crop_mp4, track_json, out_wav, dur, gpu="0"):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu,
               HF_HOME=os.path.join(VISAGE_DIR, "visage", "hf_home"))
    cmd = [VISAGE_PY, VISAGE_RUN, "--video", crop_mp4, "--out", out_wav,
           "--track", track_json, "--energy", "moving",
           "--start-sec", "0", "--dur", f"{dur:.3f}", "--seed", "0"]
    r = subprocess.run(cmd, cwd=VISAGE_DIR, env=env, capture_output=True, text=True)
    if r.returncode != 0 or not os.path.exists(out_wav):
        raise RuntimeError(f"ViSAGe failed:\nSTDOUT{r.stdout[-1500:]}\nSTDERR{r.stderr[-1500:]}")
    return r.stdout


def process(win, hfov=110.0, gpu="0", do_mocap_cond=True):
    tag = f"{win['clip']}_{win['win_f'][0]}"
    print(f"\n=== {tag}  ({win['kind']}, span {win['win_az_span']}) ===")

    # 1. crop
    meta = CR.render_window(win["clip"], win["split"], win["win_f"],
                            target_az=win["win_az_mean"], target_el=win["win_el_mean"],
                            hfov=hfov, tag=tag)
    dur = meta["win_t"][1] - meta["win_t"][0]
    print(f"  crop: {meta['n']} frames @ {meta['fps']}fps  dur {dur:.2f}s")

    # 2. tracks
    mtr = TS.mocap_track(meta)
    json.dump(mtr, open(os.path.join(HERE, "tracks", tag + ".mocap.track.json"), "w"), indent=1)
    str_ = TS.sam2_track(meta)
    json.dump(str_, open(os.path.join(HERE, "tracks", tag + ".sam2.track.json"), "w"), indent=1)
    print(f"  sam2 track: {str_['n_hit']}/{str_['n']} frames tracked")

    mocap_tj = os.path.join(HERE, "tracks", tag + ".mocap.track.json")
    sam2_tj = os.path.join(HERE, "tracks", tag + ".sam2.track.json")

    # 3. raw ViSAGe (SAM2-conditioned) + optional mocap-conditioned
    foa_dir = os.path.join(HERE, "foa")
    os.makedirs(foa_dir, exist_ok=True)
    vis_sam2 = os.path.join(foa_dir, tag + ".visage_sam2.foa.wav")
    run_visage(meta_mp4 := os.path.join(HERE, "crops", tag + ".mp4"), sam2_tj, vis_sam2, dur, gpu)
    vis_mocap = None
    if do_mocap_cond:
        vis_mocap = os.path.join(foa_dir, tag + ".visage_mocap.foa.wav")
        run_visage(meta_mp4, mocap_tj, vis_mocap, dur, gpu)

    # 4. re-steer (predicted along SAM2, oracle along mocap) from the SAM2-conditioned ViSAGe W
    pred_wav = os.path.join(foa_dir, tag + ".resteer_pred.wav")
    orac_wav = os.path.join(foa_dir, tag + ".resteer_oracle.wav")
    RW.resteer(vis_sam2, sam2_tj, pred_wav)
    RW.resteer(vis_sam2, mocap_tj, orac_wav)

    # 5. score vs mocap GT
    gt_az, gt_el = load_gt_window(win["clip"], win["split"], win["win_f"][0], win["win_f"][1])
    t0 = meta["win_t"][0]
    sc = {}
    sc["raw_visage_sam2"] = score_foa(vis_sam2, gt_az, gt_el, t0, "raw ViSAGe (SAM2 cond)", raw_frame=True)
    if vis_mocap:
        sc["raw_visage_mocap"] = score_foa(vis_mocap, gt_az, gt_el, t0, "raw ViSAGe (mocap cond)", raw_frame=True)
    sc["resteer_pred"] = score_foa(pred_wav, gt_az, gt_el, t0, "re-steer (predicted/SAM2)", raw_frame=False)
    sc["resteer_oracle"] = score_foa(orac_wav, gt_az, gt_el, t0, "re-steer (oracle/mocap)", raw_frame=False)

    # SAM2 tracker error vs mocap (pixel->angle), on tracked frames
    sam2_az = np.array([f["az_deg"] for f in str_["frames"] if f["az_deg"] is not None])
    result = dict(tag=tag, clip=win["clip"], split=win["split"], kind=win["kind"],
                  class_names=win["class_names"], win_f=win["win_f"], win_t=meta["win_t"],
                  win_az_span=win["win_az_span"], win_az=[win["win_az_start"], win["win_az_end"]],
                  win_el_mean=win["win_el_mean"], hfov=hfov,
                  sam2_n_hit=str_["n_hit"], sam2_n=str_["n"],
                  scores=sc)
    json.dump(result, open(os.path.join(HERE, "results", "seg_" + tag + ".json"), "w"), indent=1)

    make_figure(tag, win, meta, gt_az, gt_el,
                {"raw ViSAGe": vis_sam2, "re-steer pred": pred_wav, "re-steer oracle": orac_wav})
    _print_row(result)
    return result


def _print_row(r):
    s = r["scores"]
    def g(k, f): return s[k][f] if k in s else None
    print(f"  RESULT {r['tag']}: gt_span {s['resteer_oracle']['gt_span']}")
    for k in ("raw_visage_sam2", "raw_visage_mocap", "resteer_pred", "resteer_oracle"):
        if k in s:
            m = s[k]
            print(f"    {m['label']:26s} r={m['r']:+.3f} AzMAE={m['azmae_hi']:6.1f} "
                  f"span={m['est_span']:6.1f} spanComp={m['span_comp']:.2f} dAzPt={m['dAz_point']:.1f}")


def make_figure(tag, win, meta, gt_az, gt_el, foa_paths):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import soundfile as sf
    t0 = meta["win_t"][0]
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    tg = np.arange(len(gt_az)) * 0.1
    gu = np.degrees(np.unwrap(np.radians(gt_az)))
    ax.plot(tg, gu, color="#111", lw=2.6, label=f"mocap GT (span {round(float(gu.max()-gu.min()),1)}°)")
    colors = {"raw ViSAGe": "#d1495b", "re-steer pred": "#2a9d8f", "re-steer oracle": "#457b9d"}
    for lab, p in foa_paths.items():
        foa, sr = sf.read(p, always_2d=True)
        az, el, en, t = doa_with_energy(foa.T.astype(np.float64), int(sr))
        au = np.degrees(np.unwrap(np.radians(az)))
        ls = "--" if lab == "re-steer oracle" else "-"
        ax.plot(t, au, ls, color=colors[lab], lw=1.8, alpha=0.9, label=lab)
    ax.set_title(f"{tag}  [{'+'.join(win['class_names'])}, {win['kind']}]  DoA vs time", fontsize=10)
    ax.set_xlabel("time in window (s)"); ax.set_ylabel("azimuth (deg, AmbiX +=left)")
    ax.grid(alpha=0.3); ax.legend(fontsize=8, loc="best")
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "figs", tag + ".png"), dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", default=os.path.join(HERE, "results", "selected_windows.json"))
    ap.add_argument("--tag", default=None, help="only this tag (clip_winf0)")
    ap.add_argument("--index", type=int, default=None)
    ap.add_argument("--hfov", type=float, default=110.0)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--no-mocap-cond", action="store_true")
    args = ap.parse_args()
    wins = json.load(open(args.windows))
    if args.index is not None:
        wins = [wins[args.index]]
    elif args.tag:
        wins = [w for w in wins if f"{w['clip']}_{w['win_f'][0]}" == args.tag]
    for w in wins:
        try:
            process(w, hfov=args.hfov, gpu=args.gpu, do_mocap_cond=not args.no_mocap_cond)
        except Exception as e:  # noqa: BLE001
            import traceback; traceback.print_exc()
            print(f"FAIL {w['clip']}_{w['win_f'][0]}: {e}")


if __name__ == "__main__":
    main()
