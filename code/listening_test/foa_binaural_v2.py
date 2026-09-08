"""FOA (AmbiX SN3D, ACN [W,Y,Z,X]) -> binaural, parametric (DirAC-style). Version 2.

Why this exists
---------------
`foa_binaural.py` decodes a 24-speaker horizontal ring from the first-order signal and convolves
each speaker with its nearest HRIR. That is a *linear* first-order decode: its directional
selectivity is one cosine lobe wide, so a reverberant recording arrives at the ears with almost no
lateral cue left. Measured on the 2026-08 listening-test stimuli, broadband ILD spread across the
whole set was 2.18 dB for the real STARSS23 recordings and 1.40 dB for raw OmniAudio, against
6.2 dB for the re-steered conditions. Listeners scored every condition at or worse than a fixed
answer, and the ground-truth recording no better than a diotic one
(`T1_RESULTS_2026-09-02.md`). The renderer, not the listeners, was the bottleneck.

This module instead estimates, in each time-frequency band, the direction of arrival and the
diffuseness of the sound field, renders the direct part through the HRIR *at that direction*, and
the diffuse part through decorrelated diffuse-field filters. The direct part therefore carries a
full-strength ITD and ILD instead of a smeared ring sum.

What it does NOT do
-------------------
It does not invent direction. The DoA it renders is the one the FOA signal contains, so a
generator that places the source wrongly is rendered wrongly, at full sharpness -- which is the
property the listening test needs. Elevation is forced to the horizontal plane: the test reports
azimuth only, and the corpus's elevation range (~0.5 deg) is far below any audible threshold here.

Conventions
-----------
AmbiX ACN [W, Y, Z, X], SN3D. Azimuth +90 = LEFT (as everywhere in this repo).
DoA azimuth = atan2(<W*Y>, <W*X>), the same estimator `spike_week12` scores with.
"""
from __future__ import annotations

import numpy as np
import h5py
from scipy.signal import fftconvolve, resample_poly

SOFA_PATH = "<ROOT>/mmhoa/text2hoa/renderer/hrtf/kemar.sofa"

# STFT: 1024-sample analysis frame, 75% overlap, transformed at 2048 so that multiplying by a
# 384-tap HRTF is a linear (not circular) convolution.
NFRAME = 1024
NHOP = 256
NFFT = 2048

_CACHE: dict = {}


# --------------------------------------------------------------------------------------- HRIRs
def _horizontal_hrirs(sofa_path: str, sr: int):
    """(az_deg[360], ir[360,2,L]) on the horizontal plane, resampled to sr."""
    key = ("hrir", sofa_path, sr)
    if key in _CACHE:
        return _CACHE[key]
    with h5py.File(sofa_path, "r") as s:
        pos = s["SourcePosition"][:]
        fs = float(s["Data.SamplingRate"][0])
        sel = np.where(np.abs(pos[:, 1]) < 1e-6)[0]
        ir = s["Data.IR"][sel]                       # (M,2,L)
        az = pos[sel, 0] % 360.0
    order = np.argsort(az)
    az, ir = az[order], ir[order]
    if int(fs) != int(sr):
        g = np.gcd(int(sr), int(fs))
        up, dn = int(sr) // g, int(fs) // g
        ir = np.stack([[resample_poly(ir[i, c].astype(np.float64), up, dn) for c in range(2)]
                       for i in range(len(ir))])
    _CACHE[key] = (az.astype(np.float64), ir.astype(np.float64))
    return _CACHE[key]


def _hrtf_bank(sofa_path: str, sr: int):
    """Per-direction HRTF spectra at NFFT, plus the diffuse-field magnitude of each ear."""
    key = ("bank", sofa_path, sr)
    if key in _CACHE:
        return _CACHE[key]
    az, ir = _horizontal_hrirs(sofa_path, sr)
    H = np.fft.rfft(ir, n=NFFT, axis=2)              # (360,2,NFFT/2+1)
    diffuse = np.sqrt(np.mean(np.abs(H) ** 2, axis=0))   # (2,NFFT/2+1)
    _CACHE[key] = (az, H, diffuse)
    return _CACHE[key]


def _decorrelators(sr: int, diffuse_mag: np.ndarray, ms: float = 25.0, seed: int = 20260902):
    """Two independent decaying-noise IRs shaped by the diffuse-field magnitude (one per ear)."""
    key = ("dec", sr, ms, seed)
    if key in _CACHE:
        return _CACHE[key]
    n = int(sr * ms / 1000)
    rng = np.random.default_rng(seed)
    env = np.exp(-np.arange(n) / (n / 4.0))
    out = []
    for ear in range(2):
        d = rng.standard_normal(n) * env
        D = np.fft.rfft(d, n=NFFT) * diffuse_mag[ear]
        d = np.fft.irfft(D, n=NFFT)[:n]
        out.append(d / (np.sqrt(np.sum(d ** 2)) + 1e-12))
    _CACHE[key] = np.stack(out)
    return _CACHE[key]


# ----------------------------------------------------------------------------------- band edges
def _erb_bands(sr: int, nbins: int, nbands: int = 24):
    """Band edges over the rfft bins, spaced on an ERB-like scale."""
    f = np.linspace(0, sr / 2, nbins)
    e = 21.4 * np.log10(1 + 0.00437 * np.maximum(f, 1e-6))
    edges = np.linspace(e[1], e[-1], nbands + 1)
    idx = np.searchsorted(e, edges)
    idx[0], idx[-1] = 1, nbins
    return [(idx[i], max(idx[i + 1], idx[i] + 1)) for i in range(nbands)]


# --------------------------------------------------------------------------------------- render
def foa_to_binaural_dirac(foa_acn: np.ndarray, sr: int, sofa_path: str = SOFA_PATH,
                          nbands: int = 24, smooth: float = 0.6,
                          diffuse_gain: float = 1.0) -> np.ndarray:
    """foa_acn: [4,T] AmbiX SN3D [W,Y,Z,X] -> [2,T] binaural.

    smooth: recursive averaging coefficient for the per-band direction and diffuseness (0 = none).
    """
    W, Y, Z, X = [np.asarray(c, dtype=np.float64) for c in foa_acn]
    T = len(W)
    az_grid, H, diffuse_mag = _hrtf_bank(sofa_path, sr)
    dec = _decorrelators(sr, diffuse_mag)

    win = np.hanning(NFRAME + 1)[:NFRAME]
    nframes = max(1, 1 + (T - NFRAME) // NHOP + (1 if (T - NFRAME) % NHOP else 0))
    pad = (nframes - 1) * NHOP + NFRAME
    Wp, Xp, Yp = (np.pad(v, (0, max(0, pad - T))) for v in (W, X, Y))
    nbins = NFFT // 2 + 1
    bands = _erb_bands(sr, nbins, nbands)

    out = np.zeros((2, pad + NFFT), dtype=np.float64)
    dif = np.zeros(pad + NFFT, dtype=np.float64)
    st_az = np.zeros(len(bands))          # smoothed direction (complex unit vector, per band)
    st_c = np.zeros(len(bands), dtype=complex)
    st_psi = np.ones(len(bands)) * 0.5
    first = True
    for t in range(nframes):
        s = t * NHOP
        fw = np.fft.rfft(Wp[s:s + NFRAME] * win, n=NFFT)
        fx = np.fft.rfft(Xp[s:s + NFRAME] * win, n=NFFT)
        fy = np.fft.rfft(Yp[s:s + NFRAME] * win, n=NFFT)
        direct = np.zeros((2, nbins), dtype=complex)
        diffuse = np.zeros(nbins, dtype=complex)
        for b, (lo, hi) in enumerate(bands):
            w, x, y = fw[lo:hi], fx[lo:hi], fy[lo:hi]
            ix = float(np.sum(np.real(np.conj(w) * x)))
            iy = float(np.sum(np.real(np.conj(w) * y)))
            mag = float(np.sum(np.abs(w) * np.sqrt(np.abs(x) ** 2 + np.abs(y) ** 2)))
            inorm = np.hypot(ix, iy)
            # coherence-based diffuseness in [0,1]: 0 for a plane wave, ->1 for an isotropic field
            psi = 1.0 - inorm / (mag + 1e-20)
            c = complex(ix, iy) / (inorm + 1e-20)
            if first:
                st_c[b], st_psi[b] = c, psi
            else:
                st_c[b] = smooth * st_c[b] + (1 - smooth) * c
                st_psi[b] = smooth * st_psi[b] + (1 - smooth) * psi
            a = np.degrees(np.angle(st_c[b])) % 360.0
            k = int(np.argmin(np.abs(((az_grid - a + 180) % 360) - 180)))
            g_d = np.sqrt(max(0.0, 1.0 - st_psi[b]))
            g_r = np.sqrt(max(0.0, st_psi[b])) * diffuse_gain
            direct[0, lo:hi] = w * H[k, 0, lo:hi] * g_d
            direct[1, lo:hi] = w * H[k, 1, lo:hi] * g_d
            diffuse[lo:hi] = w * g_r
        first = False
        st_az[:] = np.degrees(np.angle(st_c))
        for ear in range(2):
            out[ear, s:s + NFFT] += np.fft.irfft(direct[ear], n=NFFT)
        dif[s:s + NFFT] += np.fft.irfft(diffuse, n=NFFT)

    # hann analysis window at 75% overlap sums to 1.5·(NFRAME/NHOP)/4 = 1.5
    out /= 1.5
    dif /= 1.5
    b = out[:, :T].copy()
    for ear in range(2):
        b[ear] += fftconvolve(dif[:T], dec[ear])[:T]
    return b.astype(np.float32)


# ------------------------------------------------------------------------------------- sanity
def _sanity():
    """A hard-panned plane wave must land in the right ear with a real ITD and a large ILD."""
    sr = 48000
    rng = np.random.default_rng(0)
    s = rng.standard_normal(sr).astype(np.float64)
    for az_deg in (90.0, -90.0, 0.0):
        a = np.radians(az_deg)
        foa = np.stack([s, s * np.sin(a), np.zeros_like(s), s * np.cos(a)])   # [W,Y,Z,X]
        b = foa_to_binaural_dirac(foa, sr)
        eL, eR = np.mean(b[0] ** 2), np.mean(b[1] ** 2)
        ild = 10 * np.log10((eR + 1e-12) / (eL + 1e-12))
        n = len(b[0])
        cc = np.correlate(b[0] - b[0].mean(), b[1] - b[1].mean(), "full")
        lags = np.arange(-n + 1, n)
        m = np.abs(lags) <= int(0.0012 * sr)
        itd = lags[m][np.argmax(cc[m])] / sr * 1e6   # numpy lag: negative when L leads
        print(f"az {az_deg:+6.1f}: ILD {ild:+6.2f} dB (+ = right louder)   ITD {itd:+7.1f} us "
              f"(- = source left, numpy correlate lag)")


if __name__ == "__main__":
    _sanity()
