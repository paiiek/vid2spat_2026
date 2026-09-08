"""C3-full driver: (A) PSELDnet real-STARSS23 sanity + one global (sign,offset) calibration,
then (B) decode the SAME on-disk generator FOA our DSP decoder scored, and (C) compare
PSELDnet-decoded raw-generator AzMAE vs the DSP-decoded AzMAE, per-seg + aggregate.

Metric parity with V1b/V1c scoring.py:
  - az compared to mocap az directly (both AmbiX/DCASE frame; a single global sign+offset maps
    PSELDnet's DCASE-az to the mocap frame, calibrated ONCE on real STARSS23).
  - weight = PSELDnet dominant-ACCDOA magnitude (analogue of the DSP intensity energy).
  - azmae_hi = mean |circ_diff(az,gt)| over high-weight frames (weight >= median).  headline.
  - azmae_ew = weight-normalised mean.  dAz_point = weighted single-point az error (static).
  - span / span_comp = robust az span vs GT span.
"""
from __future__ import annotations
import sys, os, json, glob
import numpy as np
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
P2 = "<ROOT>/mmhoa/icassp2027/spike_week12/V1b_phase2_dirfix"
V1C = "<ROOT>/mmhoa/icassp2027/spike_week12/V1c_omniaudio"
sys.path.insert(0, "<ROOT>/mmhoa/vid2spatial_v2/test/week12_spike")
from foa_doa import circ_diff_deg, circ_span_deg          # noqa: E402
sys.path.insert(0, P2)
from scoring import load_gt_window                        # noqa: E402
from pseldnet_infer import PSELDnet                       # noqa: E402

FOA_ROOT = "<ROOT>/mmhoa/data/starss23/foa_dev"
WINS = json.load(open("<ROOT>/mmhoa-vid2spatial/mmhoa/icassp2027/spike_week12/C4_scaleup/results/selected_windows_c4.json"))
SCORE_S = 5.0
NF = int(SCORE_S * 10)   # 50 frames @10Hz


def wrap180(a):
    return (a + 180.0) % 360.0 - 180.0


def gt_for(win):
    az, el = load_gt_window(win["clip"], win["split"], win["win_f"][0], win["win_f"][1])
    return az[:NF], el[:NF]


def metrics(az_pred, gt_az, weight, sign, offset, gt_el=None, el_pred=None):
    """az_pred/weight: PSELDnet 10Hz (>=NF frames). Apply calibration, score first NF frames."""
    az = wrap180(sign * np.asarray(az_pred[:NF]) + offset)
    w = np.asarray(weight[:NF]).astype(float)
    g = np.asarray(gt_az[:NF])
    daz = np.abs(circ_diff_deg(az, g))
    wn = w / (w.sum() + 1e-20)
    thr = np.median(w); hi = w >= thr
    azmae_ew = float(np.sum(wn * daz))
    azmae_hi = float(np.mean(daz[hi])) if hi.sum() else float("nan")
    # weighted single-point azimuth (good for static)
    IX = np.sum(np.cos(np.radians(az)) * w); IY = np.sum(np.sin(np.radians(az)) * w)
    az_pt = float(np.degrees(np.arctan2(IY, IX)))
    gt_pt = float(np.degrees(np.arctan2(np.mean(np.sin(np.radians(g))),
                                        np.mean(np.cos(np.radians(g))))))
    dAz_point = float(np.abs(circ_diff_deg(az_pt, gt_pt)))
    au = np.degrees(np.unwrap(np.radians(az))); gu = np.degrees(np.unwrap(np.radians(g)))
    r = 0.0
    if hi.sum() > 2 and np.std(au[hi]) > 1e-6 and np.std(gu[hi]) > 1e-6:
        r = float(np.corrcoef(au[hi], gu[hi])[0, 1])
    return dict(azmae_ew=round(azmae_ew, 2), azmae_hi=round(azmae_hi, 2),
                dAz_point=round(dAz_point, 2), r=round(r, 4),
                est_span=round(circ_span_deg(az), 2), gt_span=round(circ_span_deg(g), 2),
                span_comp=round(circ_span_deg(az) / max(circ_span_deg(g), 1e-6), 3))


def calibrate(raw):
    """raw: list of (az_pred[NF], gt_az[NF], weight[NF]). Grid sign in {+1,-1}, offset = weighted
    circular mean of (gt - sign*az_pred); pick the (sign,offset) minimising pooled hi-weight AzMAE."""
    best = None
    for sign in (1.0, -1.0):
        num = 0j; den = 0.0
        for az, g, w in raw:
            d = np.radians(g[:NF] - sign * np.asarray(az[:NF]))
            ww = np.asarray(w[:NF])
            num += np.sum(ww * np.exp(1j * d)); den += ww.sum()
        offset = float(np.degrees(np.angle(num / (den + 1e-20))))
        # pooled hi-weight AzMAE
        dz = []
        for az, g, w in raw:
            a = wrap180(sign * np.asarray(az[:NF]) + offset)
            w = np.asarray(w[:NF]); hi = w >= np.median(w)
            dz.append(np.abs(circ_diff_deg(a, g[:NF]))[hi])
        pooled = float(np.mean(np.concatenate(dz)))
        if best is None or pooled < best[2]:
            best = (sign, offset, pooled)
    return best[0], best[1], best[2]


def main():
    net = PSELDnet()
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)

    # ---------- (A) real-FOA sanity + calibration ----------
    real = {}   # tag -> (az_pred, gt_az, weight, gt_el, el_pred, win)
    for w in WINS:
        fp = f"{FOA_ROOT}/{w['split']}/{w['clip']}.wav"
        if not os.path.exists(fp):
            continue
        a, sr = sf.read(fp, always_2d=True)
        t0 = w["win_t"][0]
        seg = a[int(t0 * sr):int((t0 + 10.0) * sr)].T   # 10 s, ACN [W,Y,Z,X]
        az, el, wt, _ = net.doa_track(seg, sr)
        gaz, gel = gt_for(w)
        real[f"{w['clip']}_{w['win_f'][0]}"] = (az, gaz, wt, gel, el, w)
    raw = [(v[0], v[1], v[2]) for v in real.values()]
    sign, offset, pooled = calibrate(raw)
    print(f"[calib] sign={sign:+.0f} offset={offset:+.1f}° pooled_hi_AzMAE={pooled:.2f}° (n_win={len(raw)})")

    sanity = {}
    for tag, (az, gaz, wt, gel, el, w) in real.items():
        m = metrics(az, gaz, wt, sign, offset, gel, el)
        sanity[tag] = dict(kind=w["kind"], **m)
        print(f"  SANITY {tag:26s} [{w['kind']:6s}] azmae_hi={m['azmae_hi']:6.1f} "
              f"dAzPt={m['dAz_point']:6.1f} span={m['est_span']:6.1f}/{m['gt_span']:.0f}")
    json.dump(dict(sign=sign, offset=offset, pooled_hi_azmae=pooled, per_window=sanity),
              open(os.path.join(HERE, "results", "sanity_calib.json"), "w"), indent=1)

    # ---------- (B) generator decode ----------
    gen = {}
    for w in WINS:
        tag = f"{w['clip']}_{w['win_f'][0]}"
        gaz, gel = gt_for(w)
        row = dict(tag=tag, kind=w["kind"], class_names=w.get("class_names"),
                   gt_span=round(float(circ_span_deg(gaz)), 1), scores={})
        # ViSAGe raw (mocap-crop conditioned) -- ACN, 5 s -> tile to 10 s
        vis = f"{P2}/foa/{tag}.visage_sam2.foa.wav"
        if os.path.exists(vis):
            a, sr = sf.read(vis, always_2d=True)
            seg = tile_to(a.T, sr, 10.0)
            az, el, wt, _ = net.doa_track(seg, sr)
            row["scores"]["visage_raw"] = metrics(az, gaz, wt, sign, offset, gel, el)
        # OmniAudio raw -- native 10 s flac under both channel orderings, take first 5 s
        flac = f"{V1C}/omniaudio_out/{tag}.flac"
        if os.path.exists(flac):
            a, sr = sf.read(flac, always_2d=True)   # native [W,X,Y,Z]
            for hyp, idx in (("wxyz", [0, 2, 3, 1]), ("acn", [0, 1, 2, 3])):
                seg = a[:, idx].T
                az, el, wt, _ = net.doa_track(seg, sr)
                row["scores"][f"omni_{hyp}"] = metrics(az, gaz, wt, sign, offset, gel, el)
            bh = min(("wxyz", "acn"), key=lambda h: row["scores"][f"omni_{h}"]["azmae_hi"])
            row["scores"]["omni_best"] = dict(row["scores"][f"omni_{bh}"]); row["best_hyp"] = bh
        gen[tag] = row
        json.dump(row, open(os.path.join(HERE, "results", f"seg_{tag}.json"), "w"), indent=1)
        s = row["scores"]
        vv = s.get("visage_raw", {}).get("azmae_hi", float("nan"))
        oo = s.get("omni_best", {}).get("azmae_hi", float("nan"))
        print(f"  GEN {tag:26s} [{w['kind']:6s}] visage_raw={vv:6.1f} omni_best={oo:6.1f} "
              f"({row.get('best_hyp','-')})")

    json.dump(dict(calib=dict(sign=sign, offset=offset), sanity=sanity, gen=gen),
              open(os.path.join(HERE, "results", "all_results.json"), "w"), indent=1)
    print("wrote results/all_results.json")


def tile_to(x, sr, secs):
    n = int(round(secs * sr))
    if x.shape[1] >= n:
        return x[:, :n]
    reps = int(np.ceil(n / x.shape[1]))
    return np.tile(x, (1, reps))[:, :n]


if __name__ == "__main__":
    main()
