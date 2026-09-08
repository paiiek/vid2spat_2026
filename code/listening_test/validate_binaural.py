"""Machine-listener check on binaural stimuli: does the render carry the direction it should?

The 2026-08 test failed because the renderer, not the listener, lost the lateral cue. Before
another human sits down, the stimuli must pass an objective gate. This scores each rendered
stimulus with a simple binaural front end -- broadband ITD by GCC-PHAT plus per-ERB-band ILD,
matched against templates built from the same KEMAR HRIRs -- and reports the lateral error per
condition, exactly the metric the listening test uses.

Gate (fixed here, before any human runs):
  * GT and fix_orac must score <= 20 deg, the media ceiling the protocol assumes.
  * mono must sit at chance (it carries no direction at all).
  * raw must be clearly worse than the re-steered conditions, or the test cannot separate them.
"""
from __future__ import annotations
import os, sys, json, argparse
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from foa_binaural_v2 import _horizontal_hrirs, SOFA_PATH   # noqa

DS = 3                    # ITD search at 16 kHz is 62.5 us -- fine against a ~700 us range
NBANDS = 16


def _bands(sr, nbins, nbands=NBANDS, fmin=200.0, fmax=8000.0):
    f = np.linspace(0, sr / 2, nbins)
    e = 21.4 * np.log10(1 + 0.00437 * np.maximum(f, 1e-6))
    lo, hi = np.interp([fmin, fmax], f, e)
    edges = np.linspace(lo, hi, nbands + 1)
    idx = np.searchsorted(e, edges)
    return [(idx[i], max(idx[i + 1], idx[i] + 1)) for i in range(nbands)]


def _feat(L, R, sr, bands):
    """(ITD in samples at sr/DS, per-band ILD in dB)."""
    l2, r2 = resample_poly(L, 1, DS), resample_poly(R, 1, DS)
    s2 = sr // DS
    n = 1 << int(np.ceil(np.log2(max(len(l2), 8) * 2)))
    A, B = np.fft.rfft(l2, n), np.fft.rfft(r2, n)
    G = A * np.conj(B)
    G /= np.abs(G) + 1e-12
    cc = np.fft.irfft(G, n)
    m = int(0.0011 * s2)
    cc = np.concatenate([cc[-m:], cc[:m + 1]])
    itd = np.arange(-m, m + 1)[int(np.argmax(cc))]
    nb = 1 << int(np.ceil(np.log2(max(len(L), 8))))
    FL, FR = np.fft.rfft(L, nb), np.fft.rfft(R, nb)
    ild = np.array([10 * np.log10((np.sum(np.abs(FR[a:b]) ** 2) + 1e-15) /
                                  (np.sum(np.abs(FL[a:b]) ** 2) + 1e-15))
                    for a, b in _bands(sr, len(FL), len(bands))])
    return itd, ild


def templates(sr, step=2):
    az, ir = _horizontal_hrirs(SOFA_PATH, sr)
    bands = _bands(sr, 513)
    keep = np.arange(0, len(az), step)
    T = []
    for k in keep:
        itd, ild = _feat(ir[k, 0], ir[k, 1], sr, bands)
        T.append((az[k], itd, ild))
    return T, bands


def estimate_az(L, R, sr, T, bands, w_itd=1.0, w_ild=0.15):
    itd, ild = _feat(L, R, sr, bands)
    best, ba = None, None
    for a, ti, li in T:
        d = w_itd * abs(itd - ti) + w_ild * float(np.mean(np.abs(ild - li)))
        if best is None or d < best:
            best, ba = d, a
    return (ba + 180) % 360 - 180


def lateral(a):
    return np.degrees(np.arcsin(np.sin(np.radians(a))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stim", default="stimuli")
    ap.add_argument("--key", default="key.json")
    a = ap.parse_args()
    key = json.load(open(os.path.join(HERE, a.key)))
    x, sr = sf.read(os.path.join(HERE, a.stim, sorted(key)[0] + ".wav"))
    T, bands = templates(sr)
    per = {}
    rows = []
    for sid, k in sorted(key.items()):
        x, sr = sf.read(os.path.join(HERE, a.stim, sid + ".wav"))
        n = len(x)
        segs = (x[:n // 3], x[n // 3:2 * n // 3], x[2 * n // 3:])
        tt = [k["true_az_start"], k["true_az_mid"], k["true_az_end"]]
        es = [estimate_az(s[:, 0].astype(float), s[:, 1].astype(float), sr, T, bands) for s in segs]
        err = float(np.mean([abs(lateral(e) - lateral(t)) for e, t in zip(es, tt)]))
        per.setdefault(k["condition"], []).append(err)
        rows.append((sid, k["condition"], tt, es, err))
    print(f"machine-listener lateral error, {a.stim}/ + {a.key}")
    print(f"{'condition':10s} {'n':>3s} {'mean':>7s} {'median':>7s}")
    for c in ["GT", "fix_orac", "fix_pred", "raw", "mono"]:
        v = np.array(per.get(c, []))
        if len(v):
            print(f"{c:10s} {len(v):3d} {v.mean():7.1f} {np.median(v):7.1f}")
    print("\nper stimulus (true -> estimated):")
    for sid, c, tt, es, err in rows:
        print(f"  {sid} {c:9s} {'/'.join(f'{t:6.1f}' for t in tt)} -> "
              f"{'/'.join(f'{e:6.1f}' for e in es)}  err {err:5.1f}")


if __name__ == "__main__":
    main()
