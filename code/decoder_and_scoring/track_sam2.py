"""SAM2 video track of the source in a FoV crop -> world az/el(t).

Seeding: the FIRST-frame box is placed at the mocap-projected source pixel (this only
picks WHICH object to track); SAM2 then propagates VISION-ONLY through the window. The
resulting centroid pixel is mapped to world az/el via the same crop camera model. This is
the paper's *predicted* (non-oracle) DoA: pixel->angle is exact, tracking is vision.

Also emits a geometry-only 'oracle' track (mocap az/el projected to crop pixels every
frame) for (a) the oracle re-steer ceiling and (b) a robustness variant that runs raw
ViSAGe under exactly-correct spatial conditioning.

Track json (consumed by run_visage_foa energy map + resteer_world):
  {tag, fps, width, height, yaw, pitch, hfov, kind: sam2|mocap,
   frames:[{t, t_video, cx, cy, az_deg, el_deg}...]}       # t = crop-local (0..dur)
"""
from __future__ import annotations
import argparse
import json
import os
import glob
import numpy as np

import equirect_geom as G
from scoring import load_gt_window

HERE = os.path.dirname(os.path.abspath(__file__))
SAM2_CFG = "configs/sam2.1/sam2.1_hiera_b+.yaml"
SAM2_CKPT = "<ROOT>/mmhoa/vid2spatial_v2/weights/sam2.1_hiera_base_plus.pt"


def _gt_at_frames(clip, split, win_f, frame_times, t0):
    """mocap az/el sampled at each crop frame's video time (frame_times absolute)."""
    az10, el10 = load_gt_window(clip, split, win_f[0], win_f[1])  # 10 fps over window
    # index by frame offset from win_f[0]
    idx = np.clip(np.round((np.asarray(frame_times) - t0) / 0.1).astype(int), 0, len(az10) - 1)
    return az10[idx], el10[idx]


def mocap_track(meta):
    """Geometry-only: project mocap az/el into crop pixels each frame."""
    ft = meta["frame_times"]; t0 = meta["win_t"][0]
    az, el = _gt_at_frames(meta["clip"], meta["split"], meta["win_f"], ft, t0)
    frames = []
    for k, tv in enumerate(ft):
        r = G._project_azel_to_crop_pixel(az[k], el[k], meta["out_w"], meta["out_h"],
                                          meta["hfov"], meta["yaw"], meta["pitch"])
        if r is None:
            cx = cy = np.nan
        else:
            cx = float(np.clip(r[0] / meta["out_w"], 0, 1))
            cy = float(np.clip(r[1] / meta["out_h"], 0, 1))
        frames.append(dict(t=round(tv - t0, 3), t_video=round(tv, 3),
                           cx=cx, cy=cy, az_deg=float(az[k]), el_deg=float(el[k])))
    return dict(tag=meta["tag"], fps=meta["fps"], width=meta["out_w"], height=meta["out_h"],
                yaw=meta["yaw"], pitch=meta["pitch"], hfov=meta["hfov"], kind="mocap", frames=frames)


def sam2_track(meta, box_frac=0.22):
    """SAM2 vision-only track seeded from the mocap-projected first-frame box."""
    import torch
    from sam2.build_sam import build_sam2_video_predictor

    ft = meta["frame_times"]; t0 = meta["win_t"][0]
    fdir = meta["frames_dir"]
    ow, oh = meta["out_w"], meta["out_h"]
    az0, el0 = _gt_at_frames(meta["clip"], meta["split"], meta["win_f"], [ft[0]], t0)
    seed = G._project_azel_to_crop_pixel(az0[0], el0[0], ow, oh, meta["hfov"], meta["yaw"], meta["pitch"])
    if seed is None:
        raise RuntimeError("seed DoA falls outside crop frustum")
    sx, sy = seed
    bw = ow * box_frac; bh = oh * box_frac
    box = np.array([sx - bw / 2, sy - bh / 2, sx + bw / 2, sy + bh / 2], dtype=np.float32)

    n = len(glob.glob(os.path.join(fdir, "*.jpg")))
    device = torch.device("cuda")
    predictor = build_sam2_video_predictor(SAM2_CFG, SAM2_CKPT, device=device)
    cxs = [np.nan] * n; cys = [np.nan] * n
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        state = predictor.init_state(video_path=fdir)
        predictor.add_new_points_or_box(inference_state=state, frame_idx=0, obj_id=1, box=box)
        for fi, obj_ids, masks in predictor.propagate_in_video(state):
            ids = obj_ids.tolist() if hasattr(obj_ids, "tolist") else list(obj_ids)
            if 1 not in ids:
                continue
            mask = masks[ids.index(1)].cpu().numpy().squeeze()
            if mask.ndim > 2:
                mask = mask[0]
            ys, xs = np.where(mask > 0.5)
            if len(xs) and fi < n:
                cxs[fi] = float(xs.mean()); cys[fi] = float(ys.mean())
    del predictor, state
    torch.cuda.empty_cache()

    cxs = np.array(cxs, dtype=np.float64); cys = np.array(cys, dtype=np.float64)
    tracked = np.isfinite(cxs)
    n_hit = int(tracked.sum())
    # gap-fill lost frames by linear interp in pixel space so the ViSAGe energy map and
    # the predicted DoA are dense; frames stay flagged as (un)tracked for honesty.
    if 0 < n_hit < n:
        xs = np.arange(n)
        cxs = np.interp(xs, xs[tracked], cxs[tracked])
        cys = np.interp(xs, xs[tracked], cys[tracked])

    frames = []
    for k, tv in enumerate(ft[:n]):
        if not np.isfinite(cxs[k]):
            frames.append(dict(t=round(tv - t0, 3), t_video=round(tv, 3),
                               cx=None, cy=None, az_deg=None, el_deg=None, tracked=False))
            continue
        az, el = G.crop_pixel_to_azel(cxs[k], cys[k], ow, oh, meta["hfov"], meta["yaw"], meta["pitch"])
        frames.append(dict(t=round(tv - t0, 3), t_video=round(tv, 3),
                           cx=float(cxs[k] / ow), cy=float(cys[k] / oh),
                           az_deg=round(float(az), 2), el_deg=round(float(el), 2),
                           tracked=bool(tracked[k])))
    return dict(tag=meta["tag"], fps=meta["fps"], width=ow, height=oh,
                yaw=meta["yaw"], pitch=meta["pitch"], hfov=meta["hfov"], kind="sam2",
                seed_px=[round(sx, 1), round(sy, 1)], n_hit=n_hit, n=n, frames=frames)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crop", required=True, help="path to <tag>.crop.json")
    ap.add_argument("--kind", choices=["sam2", "mocap", "both"], default="both")
    args = ap.parse_args()
    meta = json.load(open(args.crop))
    base = os.path.join(HERE, "tracks", meta["tag"])
    if args.kind in ("mocap", "both"):
        tr = mocap_track(meta)
        json.dump(tr, open(base + ".mocap.track.json", "w"), indent=1)
        print(f"mocap track {meta['tag']}: {len(tr['frames'])} frames "
              f"az[{tr['frames'][0]['az_deg']:.0f}->{tr['frames'][-1]['az_deg']:.0f}]")
    if args.kind in ("sam2", "both"):
        tr = sam2_track(meta)
        json.dump(tr, open(base + ".sam2.track.json", "w"), indent=1)
        hit = [f for f in tr["frames"] if f["az_deg"] is not None]
        print(f"sam2 track {meta['tag']}: {tr['n_hit']}/{tr['n']} tracked; "
              + (f"az[{hit[0]['az_deg']:.0f}->{hit[-1]['az_deg']:.0f}]" if hit else "NO MASK"))


if __name__ == "__main__":
    main()
