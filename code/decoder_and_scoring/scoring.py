"""Score a decoded FOA's DoA(t) against STARSS23 mocap GT, energy-weighted.

Convention (Phase-1 CONFIRMED): STARSS23 metadata az/el is in the SAME frame as our
intensity-vector decoder (AmbiX ACN [W,Y,Z,X]; az 0=front, +90=left CCW). So decoded_az
is compared to mocap az DIRECTLY, no sign flip / no negation.

Metrics per the Phase-1 recipe (decoder_sanity.py): per-STFT-frame active-intensity DoA +
per-frame pressure energy; report energy-weighted AzMAE, high-energy AzMAE/elMAE, and
high-energy tracking correlation r (the headline), plus robust az span + span compression.

r for RE-STEER outputs (oracle / predicted) is absolute (we encode in the mocap frame).
For RAW ViSAGe the absolute azimuth frame is the model's own; we report r with the sign
that maximizes |r| (documented) AND the raw-frame r, plus span — following the spike.
"""
from __future__ import annotations
import sys
import numpy as np
import soundfile as sf
from scipy.signal import stft

sys.path.insert(0, "<ROOT>/mmhoa/vid2spatial_v2/test/week12_spike")
from foa_doa import circ_diff_deg, circ_span_deg  # noqa: E402

FRAME_S = 0.1  # STARSS23 metadata frame period


def doa_with_energy(foa_4xN, sr, fmin=150.0, fmax=6000.0, win_s=0.10):
    W, Y, Z, X = foa_4xN
    nfft = max(16, int(round(win_s * sr))); hop = nfft // 2
    kw = dict(fs=sr, nperseg=nfft, noverlap=nfft - hop, boundary=None, padded=False)
    f, t, Zw = stft(W, **kw)
    _, _, Zx = stft(X, **kw); _, _, Zy = stft(Y, **kw); _, _, Zz = stft(Z, **kw)
    band = (f >= fmin) & (f <= fmax)
    ix = np.real(np.conj(Zw) * Zx)[band].sum(0)
    iy = np.real(np.conj(Zw) * Zy)[band].sum(0)
    iz = np.real(np.conj(Zw) * Zz)[band].sum(0)
    energy = (np.abs(Zw) ** 2)[band].sum(0)
    az = np.degrees(np.arctan2(iy, ix))
    el = np.degrees(np.arctan2(iz, np.hypot(ix, iy)))
    return az, el, energy, t


def _corr(a, b):
    if np.std(a) < 1e-6 or np.std(b) < 1e-6:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def score_foa(foa_path, gt_az_10fps, gt_el_10fps, gt_t0, label="model",
              raw_frame=False):
    """foa_path: 4-ch wav (ACN [W,Y,Z,X]).
    gt_az_10fps/gt_el_10fps: mocap arrays at 10 fps covering the rendered window.
    gt_t0: video-time (s) of the FIRST gt sample == start of the rendered window.
    raw_frame: if True the model's absolute az frame is unknown -> also report the
               sign that maximizes |r| (for raw ViSAGe); re-steer uses raw_frame=False.
    """
    foa, sr = sf.read(foa_path, always_2d=True)
    if foa.shape[1] != 4:
        raise ValueError(f"{foa_path}: expected 4ch, got {foa.shape}")
    az, el, energy, t = doa_with_energy(foa.T.astype(np.float64), int(sr))
    # map each decode frame to a mocap frame by real time
    gi = np.clip(np.round(t / FRAME_S).astype(int), 0, len(gt_az_10fps) - 1)
    g_az = np.asarray(gt_az_10fps)[gi]
    g_el = np.asarray(gt_el_10fps)[gi]

    daz = np.abs(circ_diff_deg(az, g_az))
    w = energy / (energy.sum() + 1e-20)
    thr = np.median(energy); hi = energy >= thr

    azmae_ew = float(np.sum(w * daz))
    azmae_hi = float(np.mean(daz[hi])) if hi.sum() else float("nan")
    elmae_hi = float(np.mean(np.abs(el - g_el)[hi])) if hi.sum() else float("nan")
    # energy-weighted single-point az (good for static)
    IX = np.sum(np.cos(np.radians(az)) * energy); IY = np.sum(np.sin(np.radians(az)) * energy)
    az_ew_point = float(np.degrees(np.arctan2(IY, IX)))
    gt_ew = float(np.degrees(np.arctan2(np.mean(np.sin(np.radians(g_az))),
                                        np.mean(np.cos(np.radians(g_az))))))
    dAz_point = float(np.abs(circ_diff_deg(az_ew_point, gt_ew)))

    # tracking correlation on high-energy frames (unwrap both for slope fidelity)
    au = np.degrees(np.unwrap(np.radians(az)))
    gu = np.degrees(np.unwrap(np.radians(g_az)))
    r_raw = _corr(au[hi], gu[hi]) if hi.sum() > 2 else 0.0
    r_signres = max(r_raw, _corr(-au[hi], gu[hi])) if raw_frame else r_raw

    res = dict(
        label=label, foa=foa_path, sr=int(sr), n_frames=int(len(az)),
        azmae_ew=round(azmae_ew, 2), azmae_hi=round(azmae_hi, 2), elmae_hi=round(elmae_hi, 2),
        az_ew_point=round(az_ew_point, 1), gt_ew_point=round(gt_ew, 1), dAz_point=round(dAz_point, 2),
        r=round(r_signres, 4), r_rawframe=round(r_raw, 4),
        est_span=round(circ_span_deg(az), 2), gt_span=round(circ_span_deg(g_az), 2),
        span_comp=round(circ_span_deg(az) / max(circ_span_deg(g_az), 1e-6), 3),
        sign_flipped=bool(raw_frame and r_signres > r_raw + 1e-9),
    )
    return res


def load_gt_window(clip, split, f_start, f_end):
    """Return (az_10fps, el_10fps) mocap arrays for [f_start, f_end] (inclusive),
    one value per 100ms frame, taking the single active source's row per frame."""
    import csv
    from pathlib import Path
    csvp = Path("<ROOT>/mmhoa/data/starss23/metadata_dev") / split / f"{clip}.csv"
    rows = {}
    with open(csvp) as f:
        for line in csv.reader(f):
            fr = int(line[0])
            if f_start <= fr <= f_end:
                rows.setdefault(fr, []).append((int(line[1]), int(line[2]),
                                                float(line[3]), float(line[4])))
    az = []; el = []
    last = (0.0, 0.0)
    for fr in range(f_start, f_end + 1):
        r = rows.get(fr)
        if r:
            last = (r[0][2], r[0][3])  # az, el of first (single active) source
        az.append(last[0]); el.append(last[1])
    return np.array(az, dtype=float), np.array(el, dtype=float)


if __name__ == "__main__":
    # smoke: GT loader on a known static music segment
    az, el = load_gt_window("fold3_room22_mix007", "dev-test-tau", 738, 1228)
    print("fold3_room22_mix007 src0 music: n", len(az),
          "az mean", round(float(az.mean()), 1), "el mean", round(float(el.mean()), 1),
          "az span", round(float(az.max() - az.min()), 1))
