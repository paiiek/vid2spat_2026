"""Re-steer: re-encode ViSAGe's omni (W) content along a WORLD az/el trajectory.

The world frame here IS the AmbiX / STARSS23-mocap frame (0=front, +90=left), which is
exactly what encode_mono_to_foa expects -> NO negation (unlike the vid2spatial pipeline's
resteer.py, whose tracks are in the negated 'pipeline' frame). Track az_deg/el_deg from
track_sam2.py are already world-frame.

  predicted re-steer -> track kind 'sam2'  (the paper's deployable fix)
  oracle    re-steer -> track kind 'mocap' (upper bound; encodes along the true DoA)
"""
from __future__ import annotations
import argparse
import json
import os
import sys
import numpy as np
import soundfile as sf

sys.path.insert(0, "<ROOT>/mmhoa/vid2spatial_v2")
from vid2spatial_pkg.foa_render import encode_mono_to_foa  # noqa: E402


def _interp_track(track, t_samples):
    """Interpolate world az/el (deg) from track frames onto sample times (crop-local s).
    Skips None/NaN frames; unwraps az before interpolation."""
    fr = [f for f in track["frames"] if f["az_deg"] is not None and f["el_deg"] is not None
          and np.isfinite(f["az_deg"]) and np.isfinite(f["el_deg"])]
    if len(fr) < 2:
        raise RuntimeError(f"track {track.get('tag')} kind {track.get('kind')}: <2 valid frames")
    tt = np.array([f["t"] for f in fr], dtype=np.float64)
    az = np.array([f["az_deg"] for f in fr], dtype=np.float64)
    el = np.array([f["el_deg"] for f in fr], dtype=np.float64)
    az_u = np.degrees(np.unwrap(np.radians(az)))
    return np.interp(t_samples, tt, az_u), np.interp(t_samples, tt, el)


def resteer(foa_path, track_json, out_path):
    foa, sr = sf.read(foa_path, always_2d=True)  # [T,4] ACN [W,Y,Z,X]
    W = foa[:, 0].astype(np.float64)
    T = len(W)
    t = np.arange(T) / sr  # crop-local time (ViSAGe FOA starts at window t0)
    track = json.load(open(track_json))
    az_deg, el_deg = _interp_track(track, t)
    foa_re = encode_mono_to_foa(W, np.radians(az_deg), np.radians(el_deg))  # [4,T]
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    sf.write(out_path, foa_re.T, int(sr))
    return dict(out=out_path, sr=int(sr), n=int(T), kind=track.get("kind"),
                az_span=round(float(az_deg.max() - az_deg.min()), 1),
                W_rms=round(float(np.sqrt(np.mean(W ** 2))), 5))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--foa", required=True)
    ap.add_argument("--track", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    print(json.dumps(resteer(a.foa, a.track, a.out), indent=1))
