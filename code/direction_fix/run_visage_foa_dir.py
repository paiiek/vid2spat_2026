#!/usr/bin/env python
"""Single-video ViSAGe FOA inference.

Takes ONE video, extracts CLIP ViT-B/32 features at 4 fps over a chosen
[start, start+dur] window, runs the real `VisageForAmbisonicsGeneration` model
with classifier-free guidance (`generate_cfg`), decodes the 4 RVQ streams
through DAC (44.1 kHz), resamples to 16 kHz and writes a 4-channel FOA wav.

Adapted from the repo's batch/CSV `generate_ambi.py`.

Spatial conditioning (`--energy`):
  * moving  (default): a soft 7x7 Gaussian bump per CLIP timestep centred on the
    tracked source (cx, cy) at that timestep's video time, from a SAM2 track json
    (`--track`). Flattened ROW-MAJOR to 49, normalised to sum=1. This feeds the
    model the CORRECT, time-varying source position.
  * uniform: flat 1/49 over the 49 (7x7) CLIP patches (the old neutral default).

`direction` is kept at [0,0,1] (forward / zero-rotation) — the demo cameras are
~static; the motion is in the object, carried by the moving energy map.

Track json schema: {fps, width, height, frames:[{t, cx, cy, az_deg, el_deg}...]}
cx, cy are bbox centres normalised to [0,1]; cy is image-y DOWN (row 0 = top).
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
import torch
import torchaudio

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "repo")
sys.path.insert(0, REPO)

import clip  # noqa: E402
import dac  # noqa: E402
from modeling.visage import VisageForAmbisonicsGeneration  # noqa: E402

GRID = 7            # ViT-B/32 @224 -> 7x7 = 49 patches
SIGMA = 0.9         # Gaussian bump std (in patch units)


# ---------------------------------------------------------------------------
# CLIP feature extraction over a [start_sec, start_sec+dur] window at `fps`.
# Replicates data/infer_clip.py preprocessing (resize shorter side -> 224,
# center-crop, CLIP Normalize), but with OpenCV instead of the ffmpeg binary.
# Returns (feat[T,512], sample_times[T]).
# ---------------------------------------------------------------------------
def extract_clip_features(video_path, clip_model, clip_preprocess, device,
                          start_sec=0.0, dur=5.0, fps=4, resolution=224):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {video_path}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    n_out = int(round(dur * fps))
    normalize = clip_preprocess.transforms[-1]  # CLIP Normalize (last transform)

    frames, times = [], []
    for k in range(n_out):
        t = start_sec + k / fps
        idx = int(round(t * src_fps))
        idx = min(max(idx, 0), total - 1)
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, bgr = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        if w < h:
            nw, nh = resolution, int(round(resolution * h / w))
        else:
            nw, nh = int(round(resolution * w / h)), resolution
        rgb = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
        x = (nw - resolution) // 2
        y = (nh - resolution) // 2
        rgb = rgb[y:y + resolution, x:x + resolution]
        frames.append(rgb)
        times.append(t)
    cap.release()

    if not frames:
        raise RuntimeError("no frames extracted")
    arr = np.stack(frames).astype("float32") / 255.0
    tt = torch.from_numpy(arr).permute(0, 3, 1, 2).to(device)
    tt = normalize(tt)
    with torch.no_grad():
        feat = clip_model.encode_image(tt).float()
    return feat, np.asarray(times, dtype=np.float64)


# ---------------------------------------------------------------------------
# Gaussian energy map from a SAM2 track, in one of three modes (V1a fairness
# control). All three share the SAME 7x7 Gaussian bump (sigma), the SAME
# per-timestep normalisation (sum=1) and the SAME track — they differ ONLY in
# how the source position vs time is used, so decoded-DoA differences between
# them are attributable to the *spatial conditioning*, not to any other change:
#   * moving   : interpolate (cx,cy) at each CLIP timestep -> correct trajectory.
#   * reversed : same interpolated (cx,cy) sequence, TIME-REVERSED (source
#                appears to move the opposite way; identical marginal spatial
#                energy distribution, only temporal order flipped -> a clean
#                "wrong but equally-structured" conditioning).
#   * static   : Gaussian bump fixed at the window's MEAN (cx,cy) for all
#                timesteps (no motion; matched shape/normalisation to moving).
# Returns (emap[T,49], peaks[T]).
# ---------------------------------------------------------------------------
def _bump(row, col, rr, cc):
    g = np.exp(-((rr - row) ** 2 + (cc - col) ** 2) / (2 * SIGMA ** 2))
    flat = g.reshape(-1)                        # row-major (r*7+c)
    return flat / flat.sum()


def energy_map_from_track(track_path, sample_times, mode="moving"):
    d = json.load(open(track_path))
    fr = d["frames"]
    ts = np.array([f["t"] for f in fr], dtype=np.float64)
    cxs = np.array([f["cx"] for f in fr], dtype=np.float64)
    cys = np.array([f["cy"] for f in fr], dtype=np.float64)

    # interpolated source position at each CLIP timestep (the "moving" path)
    cx_seq = np.array([float(np.interp(t, ts, cxs)) for t in sample_times])
    cy_seq = np.array([float(np.interp(t, ts, cys)) for t in sample_times])

    if mode == "moving":
        pass
    elif mode == "reversed":
        cx_seq = cx_seq[::-1].copy()
        cy_seq = cy_seq[::-1].copy()
    elif mode == "static":
        cx_seq = np.full_like(cx_seq, float(cx_seq.mean()))
        cy_seq = np.full_like(cy_seq, float(cy_seq.mean()))
    else:
        raise ValueError(f"unknown energy mode: {mode}")

    rr, cc = np.meshgrid(np.arange(GRID), np.arange(GRID), indexing="ij")
    maps, peaks = [], []
    for cx, cy in zip(cx_seq, cy_seq):
        col = int(np.clip(int(cx * GRID), 0, GRID - 1))
        row = int(np.clip(int(cy * GRID), 0, GRID - 1))  # cy DOWN -> row
        flat = _bump(row, col, rr, cc)
        maps.append(flat)
        peaks.append(int(flat.argmax()))
    return np.stack(maps).astype("float32"), peaks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--track", default=None,
                    help="SAM2 track json (required for --energy moving)")
    ap.add_argument("--start-sec", dest="start_sec", type=float, default=0.0)
    ap.add_argument("--dur", type=float, default=5.0)
    ap.add_argument("--energy",
                    choices=["moving", "reversed", "static", "uniform"],
                    default="moving")
    ap.add_argument("--ckpt", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "ckpt", "visage"))
    ap.add_argument("--guidance_scale", type=float, default=2.5)
    ap.add_argument("--top_k", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dir-phi", dest="dir_phi", type=float, default=0.0)
    ap.add_argument("--dir-psi", dest="dir_psi", type=float, default=0.0)
    ap.add_argument("--meta", default=None,
                    help="meta json out path (default: <out w/o .foa.wav>.foa.meta.json)")
    args = ap.parse_args()

    if args.energy in ("moving", "reversed", "static") and not args.track:
        ap.error(f"--energy {args.energy} requires --track")

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # --- model (force eager attention: Turing 2080 Ti has no flash-attn) ----
    model = VisageForAmbisonicsGeneration.from_pretrained(
        args.ckpt, attn_implementation="eager").to(device).eval()
    cfg = model.config
    print(f"> loaded ViSAGe from {args.ckpt} (num_rvq={cfg.num_rvq}, "
          f"dac_sr={cfg.dac_sample_rate}, clip_fps={cfg.clip_frame_rate}, "
          f"attn={cfg._attn_implementation})")

    # --- CLIP encoder + windowed features ----------------------------------
    clip_model, clip_preprocess = clip.load("ViT-B/32", device=device)
    clip_model = clip_model.eval()
    feat, sample_times = extract_clip_features(
        args.video, clip_model, clip_preprocess, device,
        start_sec=args.start_sec, dur=args.dur, fps=cfg.clip_frame_rate)
    inputs_embeds = feat.unsqueeze(0).to(device)            # [1,T,512]
    seq = inputs_embeds.shape[1]
    t1 = args.start_sec + args.dur
    print(f"> window [{args.start_sec:.2f},{t1:.2f}]s  CLIP feats "
          f"{tuple(inputs_embeds.shape)}  (seq={seq})")

    # --- spatial conditioning ----------------------------------------------
    if args.energy in ("moving", "reversed", "static"):
        emap, peaks = energy_map_from_track(args.track, sample_times, mode=args.energy)
        energy_map = torch.from_numpy(emap).unsqueeze(0).to(
            device, inputs_embeds.dtype)                     # [1,T,49]
        emap_desc = f"{args.energy}-gaussian-sigma{SIGMA}"
        print(f"> energy: {emap_desc} from {os.path.basename(args.track)}  "
              f"peak patch k=0 -> {peaks[0]}  k={seq-1} -> {peaks[-1]}  "
              f"(moves: {peaks[0] != peaks[-1]})")
    else:
        energy_map = torch.full((1, seq, 49), 1.0 / 49.0,
                                dtype=inputs_embeds.dtype, device=device)
        peaks, emap_desc = None, "uniform-1/49"
        print(f"> energy: {emap_desc}")
    _phi=np.radians(args.dir_phi); _psi=np.radians(args.dir_psi)
    _roty=np.array([[np.cos(_phi),0,np.sin(_phi)],[0,1,0],[-np.sin(_phi),0,np.cos(_phi)]])
    _rotx=np.array([[1,0,0],[0,np.cos(_psi),-np.sin(_psi)],[0,np.sin(_psi),np.cos(_psi)]])
    _dv=(_roty@_rotx@np.array([0.0,0.0,1.0])).astype(np.float32)
    print("> direction phi=%.1f psi=%.1f -> %s"%(args.dir_phi,args.dir_psi,_dv.tolist()))
    direction = torch.tensor([_dv.tolist()], dtype=inputs_embeds.dtype, device=device)

    # --- DAC (44.1 kHz to match dac_sample_rate) ----------------------------
    dac_path = dac.utils.download(model_type="16khz"
                                  if cfg.dac_sample_rate == 16000 else "44khz")
    dac_model = dac.DAC.load(dac_path).to(device).eval()
    resample = (None if cfg.dac_sample_rate == 16000
                else torchaudio.transforms.Resample(44100, 16000).to(device))

    # --- generate (seed for reproducibility; generate_cfg samples) ----------
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    model.guidance_debug = True
    with torch.no_grad():
        codes = model.generate_cfg(
            inputs_embeds, direction=direction, energy_map=energy_map,
            do_sample=True, top_k=args.top_k,
            guidance_scale=args.guidance_scale)
        codes = codes.transpose(-1, -2)                     # [1,36,T]
        print(f"> generated codes: {tuple(codes.shape)}")
        audios = []
        for i in range(4):
            ch = codes[:, i * cfg.num_rvq:(i + 1) * cfg.num_rvq]
            z = dac_model.quantizer.from_codes(ch)[0]
            audios.append(dac_model.decode(z).detach())
        audio = torch.cat(audios, dim=1)                    # [1,4,samples]
        if resample is not None:
            audio = resample(audio)

    out = audio[0].cpu()                                    # [4,samples]
    rms = out.pow(2).mean(dim=1).sqrt()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torchaudio.save(args.out, out, 16000)
    print(f"> wrote {args.out}  shape={tuple(out.shape)}  sr=16000")
    print("> per-channel RMS (W,Y,Z,X order): "
          + ", ".join(f"{v:.5f}" for v in rms.tolist()))

    # --- meta ---------------------------------------------------------------
    if args.meta:
        meta_path = args.meta
    elif args.out.endswith(".foa.wav"):
        meta_path = args.out[:-len(".foa.wav")] + ".foa.meta.json"
    else:
        meta_path = os.path.splitext(args.out)[0] + ".meta.json"
    meta = {
        "video": args.video,
        "video_t0": args.start_sec,
        "video_t1": t1,
        "seq": seq,
        "n_samples": int(out.shape[1]),
        "sr": 16000,
        "seed": args.seed,
        "energy_map": emap_desc,
        "direction": _dv.tolist(),
        "guidance_scale": args.guidance_scale,
        "top_k": args.top_k,
        "per_channel_rms_WYZX": [round(v, 6) for v in rms.tolist()],
    }
    if peaks is not None:
        meta["peak_patch_k0"] = peaks[0]
        meta["peak_patch_klast"] = peaks[-1]
    json.dump(meta, open(meta_path, "w"), indent=2)
    print(f"> wrote {meta_path}")


if __name__ == "__main__":
    main()
