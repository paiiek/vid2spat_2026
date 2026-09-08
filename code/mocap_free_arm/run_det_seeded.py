"""E2 — detector-seeded (fully mocap-free) re-steer, closing the Tier-1 deployability gap.

The paper's 'predicted' re-steer seeds SAM2 with the MOCAP-projected first-frame box, so
it is not mocap-free. Here we replace that seed with an OFF-THE-SHELF open-vocabulary
detector (Grounding-DINO) prompted with the source's class (as an audio classifier would
supply at deployment). Everything downstream is identical (same SAM2 propagation, the same
already-generated ViSAGe W, the same resteer + mocap scoring).

Three conditions per moving segment (13 movers):
  mocap_seed      : existing predicted re-steer (mocap-projected seed box)      [paper's number]
  det_auto        : highest-confidence class-matching detection (FULLY mocap-free) [deployable]
  det_attrib_oracle: the detection whose centre az is nearest the mocap az0
                     (attribution given, isolates detector+SAM2 localization quality)
This decomposes the mocap-free gap into ATTRIBUTION (which object) vs LOCALIZATION.

Note: the FoV crop is still mocap-pointed (yaw/pitch = mean mocap az/el) — documented as a
residual dependency; this experiment removes the sharper SEED dependency (which object).
"""
from __future__ import annotations
import os, sys, json, glob
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
V1B = os.path.join(HERE, "..", "V1b_phase2")
sys.path.insert(0, V1B)
sys.path.insert(0, "<ROOT>/mmhoa/vid2spatial_v2/test/week12_spike")

import equirect_geom as G          # noqa: E402
import resteer_world as RW         # noqa: E402
from scoring import score_foa, load_gt_window  # noqa: E402

FOA_DIR = os.path.join(V1B, "foa")
TRACK_DIR = os.path.join(HERE, "results", "tracks")
os.makedirs(TRACK_DIR, exist_ok=True)
SAM2_CFG = "configs/sam2.1/sam2.1_hiera_b+.yaml"
SAM2_CKPT = "<ROOT>/mmhoa/vid2spatial_v2/weights/sam2.1_hiera_base_plus.pt"

CLASS_PROMPT = {
    "domestic": "a vacuum cleaner. a household appliance. a machine. a blender. a person.",
    "instrument": "a musical instrument. a guitar. a piano. a drum. a person playing music.",
    "music": "a loudspeaker. a musical instrument. a person singing.",
}

_gdino = {}


def detect(frame_path, prompt, thr=0.20):
    import torch
    from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
    if not _gdino:
        mid = "IDEA-Research/grounding-dino-tiny"
        _gdino["p"] = AutoProcessor.from_pretrained(mid)
        _gdino["m"] = AutoModelForZeroShotObjectDetection.from_pretrained(mid).to("cuda").eval()
    proc, model = _gdino["p"], _gdino["m"]
    img = Image.open(frame_path).convert("RGB")
    inp = proc(images=img, text=prompt, return_tensors="pt").to("cuda")
    with torch.no_grad():
        out = model(**inp)
    r = proc.post_process_grounded_object_detection(
        out, inp.input_ids, threshold=thr, text_threshold=thr,
        target_sizes=[img.size[::-1]])[0]
    dets = [dict(box=[float(x) for x in b], score=float(s))
            for b, s in zip(r["boxes"].tolist(), r["scores"].tolist())]
    return dets, img.size  # size=(w,h)


def sam2_track_box(meta, box):
    """SAM2 vision-only track seeded from an explicit crop-pixel box (copy of
    track_sam2.sam2_track's propagation, box supplied instead of mocap seed)."""
    import torch
    from sam2.build_sam import build_sam2_video_predictor
    ft = meta["frame_times"]; t0 = meta["win_t"][0]
    fdir = meta["frames_dir"]; ow, oh = meta["out_w"], meta["out_h"]
    n = len(glob.glob(os.path.join(fdir, "*.jpg")))
    device = torch.device("cuda")
    predictor = build_sam2_video_predictor(SAM2_CFG, SAM2_CKPT, device=device)
    cxs = [np.nan] * n; cys = [np.nan] * n
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        state = predictor.init_state(video_path=fdir)
        predictor.add_new_points_or_box(inference_state=state, frame_idx=0, obj_id=1,
                                        box=np.array(box, dtype=np.float32))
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
    cxs = np.array(cxs); cys = np.array(cys)
    tracked = np.isfinite(cxs); n_hit = int(tracked.sum())
    if 0 < n_hit < n:
        xi = np.arange(n)
        cxs = np.interp(xi, xi[tracked], cxs[tracked])
        cys = np.interp(xi, xi[tracked], cys[tracked])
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
    return dict(tag=meta["tag"], fps=meta["fps"], width=ow, height=oh, yaw=meta["yaw"],
                pitch=meta["pitch"], hfov=meta["hfov"], kind="det_sam2", n_hit=n_hit, n=n,
                frames=frames)


def box_center_az(box, meta):
    cx = 0.5 * (box[0] + box[2]); cy = 0.5 * (box[1] + box[3])
    az, el = G.crop_pixel_to_azel(cx, cy, meta["out_w"], meta["out_h"],
                                  meta["hfov"], meta["yaw"], meta["pitch"])
    return az


def main():
    segs = []
    for p in sorted(glob.glob(os.path.join(V1B, "results", "seg_*.json"))):
        s = json.load(open(p))
        if s.get("kind") == "moving":
            segs.append(s)
    print(f"{len(segs)} moving segments")
    rows = []
    for s in segs:
        tag = s["tag"]; clip = s["clip"]; split = s["split"]
        meta = json.load(open(os.path.join(V1B, "crops", tag + ".crop.json")))
        cls = (s.get("class_names") or ["domestic"])[0]
        prompt = CLASS_PROMPT.get(cls, CLASS_PROMPT["domestic"])
        f0 = os.path.join(meta["frames_dir"], "00000.jpg")
        vis_sam2 = os.path.join(FOA_DIR, tag + ".visage_sam2.foa.wav")
        if not os.path.exists(vis_sam2):
            print(f"  {tag}: no vis_sam2, skip"); continue
        # GT window + mocap az0 for attribution-oracle + scoring
        f0f, f1f = s["win_f"]
        gt_az, gt_el = load_gt_window(clip, split, f0f, f1f)
        t0 = s["win_t"][0]
        az0 = float(gt_az[0])
        dets, size = detect(f0, prompt)
        row = {"tag": tag, "cls": cls, "n_det": len(dets), "mocap_az0": round(az0, 1)}
        if not dets:
            row["det_auto"] = None; rows.append(row); print(f"  {tag}: NO DETECTION"); continue
        det_auto = max(dets, key=lambda d: d["score"])
        det_attr = min(dets, key=lambda d: abs(((box_center_az(d["box"], meta) - az0 + 180) % 360) - 180))
        variants = {"det_auto": det_auto["box"], "det_attrib_oracle": det_attr["box"]}
        row["det_auto_score"] = round(det_auto["score"], 3)
        row["det_auto_az"] = round(box_center_az(det_auto["box"], meta), 1)
        row["det_attr_az"] = round(box_center_az(det_attr["box"], meta), 1)
        for name, box in variants.items():
            tr = sam2_track_box(meta, box)
            tj = os.path.join(TRACK_DIR, f"{tag}.{name}.track.json")
            json.dump(tr, open(tj, "w"), indent=1)
            foa = os.path.join(TRACK_DIR, f"{tag}.{name}.foa.wav")
            RW.resteer(vis_sam2, tj, foa)
            sc = score_foa(foa, gt_az, gt_el, t0, name)
            row[name] = {"azmae_hi": sc["azmae_hi"], "azmae_ew": sc["azmae_ew"],
                         "r": sc["r"], "n_hit": tr["n_hit"]}
        # existing mocap-seeded predicted (from seg json) for direct comparison
        row["mocap_seed_azmae_hi"] = s.get("scores", {}).get("resteer_pred", {}).get("azmae_hi")
        row["oracle_azmae_hi"] = s.get("scores", {}).get("resteer_oracle", {}).get("azmae_hi")
        rows.append(row)
        print(f"  {tag} [{cls}] mocap_az0={az0:.0f} | det_auto az={row['det_auto_az']} "
              f"AzMAE={row['det_auto']['azmae_hi']} | attr_oracle AzMAE={row['det_attrib_oracle']['azmae_hi']} "
              f"| mocap-seed={row['mocap_seed_azmae_hi']}")
    json.dump(rows, open(os.path.join(HERE, "results", "det_seeded.json"), "w"), indent=2)

    def col(k, sub="azmae_hi"):
        v = [r[k][sub] for r in rows if r.get(k) and isinstance(r[k], dict) and r[k].get(sub) is not None]
        return np.array(v, dtype=float)
    ms = np.array([r["mocap_seed_azmae_hi"] for r in rows if r.get("mocap_seed_azmae_hi") is not None])
    print("\n=== moving AzMAE_hi (deg), n movers ===")
    print(f"mocap_seed (paper)      : mean={ms.mean():.1f} median={np.median(ms):.1f} n={ms.size}")
    for k in ["det_attrib_oracle", "det_auto"]:
        v = col(k)
        print(f"{k:24s}: mean={v.mean():.1f} median={np.median(v):.1f} n={v.size}")
    print("\nwrote results/det_seeded.json")


if __name__ == "__main__":
    main()
