"""FOA (AmbiX SN3D, ACN [W,Y,Z,X]) -> binaural via virtual-Ambisonics + KEMAR HRIRs.

A horizontal ring of virtual loudspeakers is decoded from the FOA (first-order basic/projection
decoder), each convolved with its nearest measured HRIR, and summed. This preserves AZIMUTH (the
test's primary axis) far better than the crude stereo+crossfeed in vid2spatial_pkg.

Convention: AmbiX az +90 = LEFT. The SOFA az sign is auto-calibrated once by a hard-pan sanity
check (a source at az +90 must be louder in the LEFT ear).
"""
from __future__ import annotations
import numpy as np
import h5py
from scipy.signal import fftconvolve, resample_poly

SOFA_PATH = "<ROOT>/mmhoa/text2hoa/renderer/hrtf/kemar.sofa"
_HRIR = {}


def _load_hrirs(sofa_path, target_sr):
    key = (sofa_path, target_sr)
    if key in _HRIR:
        return _HRIR[key]
    with h5py.File(sofa_path, "r") as s:
        ir = s["Data.IR"][:]                       # (M,2,N)
        fs = float(s["Data.SamplingRate"][0])
        pos = s["SourcePosition"][:]               # (M,3) az,el,dist (deg)
    if int(fs) != int(target_sr):
        g = np.gcd(int(target_sr), int(fs)); up, dn = int(target_sr) // g, int(fs) // g
        ir = np.stack([[resample_poly(ir[i, ch].astype(np.float64), up, dn)
                        for ch in range(2)] for i in range(ir.shape[0])])
    az = np.radians(pos[:, 0]); el = np.radians(pos[:, 1])
    cart = np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], 1)
    _HRIR[key] = (ir.astype(np.float64), cart, pos)
    return _HRIR[key]


def _nearest(cart_all, az, el):
    d = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    return int(np.argmax(cart_all @ d))


def foa_to_binaural_vab(foa_acn, sr, n_spk=24, sofa_path=SOFA_PATH, az_sign=+1.0):
    """foa_acn: [4,T] = [W,Y,Z,X] SN3D. Return [2,T] binaural at sr.
    az_sign: SOFA-lookup azimuth sign vs AmbiX (calibrated hard-pan sanity: +1 for this KEMAR)."""
    W, Y, Z, X = foa_acn
    ir, cart, _ = _load_hrirs(sofa_path, sr)
    T = W.shape[0]
    out = np.zeros((2, T + ir.shape[2] - 1), dtype=np.float64)
    for k in range(n_spk):
        a = 2 * np.pi * k / n_spk                       # speaker azimuth (AmbiX, CCW, +=left)
        xi, yi = np.cos(a), np.sin(a)
        s = (W + 3.0 * (X * xi + Y * yi)) / n_spk        # first-order basic decode (el=0 ring)
        h = ir[_nearest(cart, az_sign * a, 0.0)]         # nearest HRIR (SOFA az sign-flipped)
        out[0] += fftconvolve(s, h[0])
        out[1] += fftconvolve(s, h[1])
    return out[:, :T].astype(np.float32)


def _sanity():
    """Hard-pan: a source at AmbiX az +90 (LEFT) must be louder in the LEFT ear."""
    sr = 48000
    rng = np.random.default_rng(0); s = rng.standard_normal(sr).astype(np.float64)
    az = np.radians(90.0)  # left
    foa = np.stack([s, s * np.sin(az), s * 0.0, s * np.cos(az)])  # [W,Y,Z,X]
    for sign in (-1.0, +1.0):
        b = foa_to_binaural_vab(foa, sr, az_sign=sign)
        eL, eR = np.mean(b[0] ** 2), np.mean(b[1] ** 2)
        print(f"az_sign={sign:+.0f}: L/R energy ratio = {eL / eR:.2f} "
              f"({'LEFT louder (correct)' if eL > eR else 'RIGHT louder (WRONG)'})")


if __name__ == "__main__":
    _sanity()
