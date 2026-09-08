"""E5-C / E5-D — re-run both re-rankers on RECTILINEAR re-projections of each candidate.

Motivation, and its own refutation, both recorded before running:
    E5-A (ImageBind) and E5-B (TalkNet) were fed equirect pixel crops, while both models are trained
    on perspective imagery. The obvious remedy is to render each candidate as a normal camera would
    see it. BUT `e5c_distortion_probe.py` then measured how distorted these faces actually are:
    pooled |elevation| median 8.2 deg, so the equirect stretch 1/cos(el) is 1.01x median and 1.22x
    at worst. There is almost nothing to un-distort.

PRE-REGISTERED EXPECTATION (written before this script was first run)
    Re-projection will change results only marginally, because the distortion it corrects is ~1%.
    Any large change would be evidence that something OTHER than distortion differs between the two
    crop paths -- most likely framing or interpolation -- and should be investigated, not celebrated.
    A pooled improvement that merely moves ASD from "worse than top-1" to "equal to top-1" is not a
    positive result.

WHAT IS HELD FIXED
    Identical detections, tracks, audio, statistic (per-segment frame median), and the same
    3-rule comparison as E5-B. ONLY the pixel path from frame to model input changes:
      E5-B : crop the equirect box (TalkNet's 2.8*bs window) -> resize 224 -> centre 112
      E5-C : render a rectilinear view centred on the box at FOV = 2.8 * angular size -> 224
             -> centre 112
    So the comparison isolates re-projection.
"""
from __future__ import annotations
import os, sys, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.join(HERE, "talknet_repo"), os.path.join(HERE, "imagebind_repo"),
          os.path.join(HERE, "..", "E4_param_method"), os.path.join(HERE, "..", "V1b_phase2"),
          os.path.join(HERE, "..", "E2_detector_seeded")):
    sys.path.insert(0, p)

import cv2                                                        # noqa: E402
import e5_compat  # noqa: F401,E402
import torch                                                      # noqa: E402
import e5b_asd_rerank as B                                        # noqa: E402
from equirect_perspective import reproject, box_to_azel           # noqa: E402
from talkNet import talkNet                                       # noqa: E402
from imagebind.models import imagebind_model                      # noqa: E402
from imagebind.models.imagebind_model import ModalityType         # noqa: E402
from imagebind import data as ib_data                             # noqa: E402

CS = 0.40                 # TalkNet's cropScale, reused so the framing matches E5-B
FOV_MULT = 2.8            # = 1 + 2*CS + 1 ... the same 2.8*bs window, expressed as an FOV
OUT = os.path.join(HERE, "e5cd_reproject.json")
TMP = os.path.join(HERE, "_tmp_reproj"); os.makedirs(TMP, exist_ok=True)


def face_seq_reproj(track, frame_paths, W, H):
    """E5-B's face_seq, but the crop is a rectilinear render instead of equirect pixels.

    FRAMING MATTERS AND WAS GOT WRONG FIRST TIME. TalkNet's window is not centred on the face box:
    it runs y from centre-bs to centre+1.8*bs, i.e. its centre sits 0.4*bs BELOW the box centre, so
    chin and neck are included. Re-projecting symmetrically about the box centre changes the framing
    the model was trained on, and did so badly (ASD 63.0 -> 93.3 deg). We therefore aim the virtual
    camera 0.4*bs lower, reproducing their geometry in angle rather than in pixels.
    """
    idx = sorted(track["frames"])
    out = []
    for fi in idx:
        cx, cy, box, sc = track["frames"][fi]
        img = cv2.imread(frame_paths[fi])
        az, el, aw, ah = box_to_azel(box, W, H)
        bs_px = max(box[2] - box[0], box[3] - box[1]) / 2.0
        el_c = el - (0.4 * bs_px) / H * 180.0          # aim 0.4*bs downward, as TalkNet does
        fov = float(np.clip(FOV_MULT * bs_px / H * 180.0, 8.0, 100.0))
        p = reproject(img, az, el_c, fov, out=224)
        g = cv2.cvtColor(p, cv2.COLOR_BGR2GRAY)
        out.append(g[56:168, 56:168])
    return np.array(out) if out else None


def crop_reproj_rgb(img, box, W, H, mult=1.6, out=224):
    az, el, aw, ah = box_to_azel(box, W, H)
    fov = float(np.clip(mult * max(aw, ah), 6.0, 100.0))
    return reproject(img, az, el, fov, out=out)


def main():
    print("loading models ...")
    s = talkNet(); s.loadParameters(os.path.join(HERE, "talknet_repo", "pretrain_TalkSet.model"))
    s.eval()
    ib = imagebind_model.imagebind_huge(pretrained=True).eval().to("cuda")

    rows = []
    for seg in B.select_speech_segments():
        tag = seg["tag"]; t0, t1 = seg["win_t"]; f0, f1 = seg["win_f"]
        fps_paths = B.frames_25fps(seg["clip"], seg["split"], t0, t1, tag)
        per_frame, size = B.detect_faces(fps_paths)
        W, H = size
        gt = np.asarray(B.load_gt_window(seg["clip"], seg["split"], f0, f1)[0])
        af = B.mfcc_16k(seg["clip"], seg["split"], t0, t1)
        tracks = B.link_tracks(per_frame, W)
        n = len(fps_paths)

        # --- E5-C: ASD on re-projected faces
        scored = []
        for tr in tracks:
            if len(tr["frames"]) < B.MIN_TRACK * n:
                continue
            vf = face_seq_reproj(tr, fps_paths, W, H)
            if vf is None:
                continue
            v = B.talknet_score(s, af, vf)
            if v is not None:
                scored.append((v, tr))
        best_tr = max(scored, key=lambda x: x[0])[1] if scored else None

        # --- E5-D: ImageBind on re-projected crops, audio = W channel of this window
        w, sr = None, None
        import soundfile as sf
        p = os.path.join(B.FOA_DIR, seg["split"], seg["clip"] + ".wav")
        srr = sf.info(p).samplerate
        a, _ = sf.read(p, start=int(t0 * srr), stop=int(t1 * srr), always_2d=True)
        wav = os.path.join(TMP, "seg.wav"); sf.write(wav, a[:, 0].astype(np.float32), srr)
        with torch.no_grad():
            ae = ib({ModalityType.AUDIO: ib_data.load_and_transform_audio_data([wav], "cuda")})
        aemb = ae[ModalityType.AUDIO][0]; aemb = aemb / aemb.norm()

        def gt_at(fi):
            return float(gt[int(np.clip(round((fi / B.FPS) / 0.1), 0, len(gt) - 1))])

        def az_of(cx):
            return B.az_from_equirect_cx(cx / W, B.SIGN)

        e_top, e_asd, e_ib, e_orc = [], [], [], []
        for fi, dets in enumerate(per_frame):
            if not dets:
                continue
            g = gt_at(fi)
            cands = np.array([az_of(d[0]) for d in dets])
            ti = int(np.argmax([d[3] for d in dets]))
            e_top.append(abs(float(B.circ(cands[ti], g))))
            e_orc.append(float(np.min(np.abs(B.circ(cands, g)))))
            e_asd.append(abs(float(B.circ(az_of(best_tr["frames"][fi][0]), g)))
                         if best_tr is not None and fi in best_tr["frames"] else e_top[-1])
            # ImageBind on this frame's candidates, re-projected
            if fi % 5 == 0:                       # every 5th frame: 25fps -> 5fps for cost parity
                img = cv2.imread(fps_paths[fi])
                paths = []
                for ci, d in enumerate(dets):
                    q = os.path.join(TMP, f"c{ci:03d}.jpg")
                    cv2.imwrite(q, crop_reproj_rgb(img, d[2], W, H)); paths.append(q)
                with torch.no_grad():
                    ve = ib({ModalityType.VISION:
                             ib_data.load_and_transform_vision_data(paths, "cuda")})
                v = ve[ModalityType.VISION]; v = v / v.norm(dim=-1, keepdim=True)
                bi = int(torch.argmax(v @ aemb).item())
                e_ib.append(abs(float(B.circ(cands[bi], g))))

        if len(e_top) < 5:
            print(f"  {tag}: too few frames"); continue
        rows.append(dict(tag=tag, n=len(e_top),
                         top1=round(float(np.median(e_top)), 2),
                         asd_reproj=round(float(np.median(e_asd)), 2),
                         ib_reproj=round(float(np.median(e_ib)), 2) if e_ib else None,
                         oracle=round(float(np.median(e_orc)), 2),
                         n_tracks=len(scored)))
        print(f"  {tag:30s} top1 {rows[-1]['top1']:6.1f}  ASD-rp {rows[-1]['asd_reproj']:6.1f}  "
              f"IB-rp {str(rows[-1]['ib_reproj']):>6s}  orc {rows[-1]['oracle']:5.1f}")

    def agg(k):
        v = np.array([r[k] for r in rows if r[k] is not None], float)
        return dict(n=len(v), median=round(float(np.median(v)), 1), mean=round(float(v.mean()), 1))

    summary = {k: agg(k) for k in ("top1", "asd_reproj", "ib_reproj", "oracle")}
    wa = sum(1 for r in rows if r["asd_reproj"] < r["top1"])
    la = sum(1 for r in rows if r["asd_reproj"] > r["top1"])
    wi = sum(1 for r in rows if r["ib_reproj"] is not None and r["ib_reproj"] < r["top1"])
    li = sum(1 for r in rows if r["ib_reproj"] is not None and r["ib_reproj"] > r["top1"])
    print("\n=== E5-C/D SUMMARY (per-segment frame median, RECTILINEAR crops) ===")
    for k, d in summary.items():
        print(f"  {k:12s} n{d['n']:3d}  median {d['median']:6.1f}  mean {d['mean']:6.1f}")
    print(f"\n  ASD-reproj vs top-1 : {wa} better, {la} worse")
    print(f"  IB-reproj  vs top-1 : {wi} better, {li} worse")
    print("\n  E5-B (equirect crops) was: top1 41.8 / ASD 63.0 / oracle 3.8")

    json.dump(dict(fov_mult=FOV_MULT, statistic="per-segment frame median",
                   note="rectilinear re-projection of each candidate; detections/tracks/audio "
                        "identical to E5-B, only the pixel path changes",
                   summary=summary, asd_win=wa, asd_loss=la, ib_win=wi, ib_loss=li,
                   rows=rows), open(OUT, "w"), indent=1)
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
