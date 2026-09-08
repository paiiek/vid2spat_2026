"""E5-B — does ACTIVE SPEAKER DETECTION recover the attribution gap on speech movers?

Arm B of E5_PREREGISTRATION.md. Motivated by where the error actually is: the paper's worst
failures are speech segments landing near-antipodal (154--164 deg), "the detector having confidently
grounded the wrong person among several equally person-shaped candidates". ASD is the mature,
task-specific answer to exactly that, and unlike ImageBind (E5-A, negative) it is temporally
aligned and trained for sounding-person identification rather than generic correspondence.

WHAT CHANGED FROM THE DEPLOYED PIPELINE, AND WHY
    * 25 fps, not 5. Lip coupling lives at tens of milliseconds; at 5 fps any ASD score is noise.
      E4-AV already lost partly to this and the pre-registration required fixing it before Arm B
      counts as evidence.
    * Candidates are FACE boxes, not person boxes, because ASD scores faces. All three rules below
      therefore operate in the same face-candidate space, which keeps the comparison internally
      valid (the E4-R design). Absolute numbers are consequently NOT interchangeable with the
      deployed person-box figures; only the rule-vs-rule relation is claimed.

RULES (identical candidate sets, one forward pass)
    top1   : highest detector score  -- the naive ranking, our baseline
    asd    : highest TalkNet talking score over the face's track
    oracle : closest to mocap azimuth -- ceiling, uses mocap, never deployable

NON-CIRCULARITY
    Audio is the W (omni) channel only, so direction cannot leak into the score. The scorer sees a
    grayscale face crop and audio, never a box coordinate. No mocap in the selection path. Nothing
    is fitted; one fixed configuration for every segment.

STATISTIC
    Per segment: MEDIAN over frames, then median/mean over segments
    (see E4_STATISTIC_RECONCILIATION_2026-08-07.md).
"""
from __future__ import annotations
import os, sys, json, glob, subprocess, math
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.join(HERE, "talknet_repo"), os.path.join(HERE, "..", "E4_param_method"),
          os.path.join(HERE, "..", "V1b_phase2"), os.path.join(HERE, "..", "E2_detector_seeded")):
    sys.path.insert(0, p)

import cv2                                                       # noqa: E402
import torch                                                     # noqa: E402
import soundfile as sf                                           # noqa: E402
from scipy.signal import resample_poly, medfilt                  # noqa: E402
from python_speech_features import mfcc                          # noqa: E402
import run_det_seeded as DET                                     # noqa: E402
from scoring import load_gt_window                               # noqa: E402
from equirect_param_doa import az_from_equirect_cx               # noqa: E402
from equirect_param_doa_speech import select_speech_segments     # noqa: E402
from talkNet import talkNet                                      # noqa: E402

VIDEO = "<ROOT>/mmhoa/data/starss23/video_dev"
FOA_DIR = "<ROOT>/mmhoa/data/starss23/foa_dev"
FFMPEG = "<ROOT>/miniforge3/bin/ffmpeg"   # same binary the deployed pipeline uses
FPS = 25                    # the whole point of Arm B
SIGN = 1.0                  # unchanged global calibration, NOT re-fit
THR = 0.20                  # unchanged detector threshold
FACE_PROMPT = "a human face."
MIN_TRACK = 0.30            # a track must cover this fraction of frames to be scored
GATE_PX = 120               # nearest-centre linking gate, pixels
OUT = os.path.join(HERE, "e5b_asd.json")
DURATIONS = (1, 2, 3)       # TalkNet averages scores over several context lengths


def circ(a, b):
    return (np.asarray(a) - np.asarray(b) + 180.0) % 360.0 - 180.0


def frames_25fps(clip, split, t0, t1, tag):
    fdir = os.path.join(HERE, "frames25", tag)
    os.makedirs(fdir, exist_ok=True)
    for f in glob.glob(os.path.join(fdir, "*.jpg")):
        os.remove(f)
    subprocess.run([FFMPEG, "-v", "error", "-ss", str(t0), "-t", str(t1 - t0),
                    "-i", os.path.join(VIDEO, split, clip + ".mp4"),
                    "-r", str(FPS), os.path.join(fdir, "%05d.jpg"), "-y"], check=True)
    return sorted(glob.glob(os.path.join(fdir, "*.jpg")))


def mfcc_16k(clip, split, t0, t1):
    p = os.path.join(FOA_DIR, split, clip + ".wav")
    sr = sf.info(p).samplerate
    a, _ = sf.read(p, start=int(t0 * sr), stop=int(t1 * sr), always_2d=True)
    w = a[:, 0].astype(np.float64)                      # W = omni, direction-free
    g = math.gcd(int(sr), 16000)
    w16 = resample_poly(w, 16000 // g, int(sr) // g)
    return mfcc(w16, 16000, numcep=13, winlen=0.025, winstep=0.010)


def detect_faces(frame_paths):
    per_frame = []
    for fp in frame_paths:
        dets, size = DET.detect(fp, FACE_PROMPT, thr=THR)
        per_frame.append([(0.5 * (d["box"][0] + d["box"][2]),
                           0.5 * (d["box"][1] + d["box"][3]),
                           d["box"], d["score"]) for d in dets])
    return per_frame, size


def link_tracks(per_frame, w):
    """Nearest-centre linking with a gate; equirect x wraps."""
    tracks = []
    for fi, dets in enumerate(per_frame):
        used = set()
        for tr in tracks:
            if not tr["alive"]:
                continue
            best, bd = None, 1e9
            for j, (cx, cy, box, sc) in enumerate(dets):
                if j in used:
                    continue
                dx = abs(cx - tr["last"][0]); dx = min(dx, w - dx)
                d = math.hypot(dx, cy - tr["last"][1])
                if d < bd:
                    best, bd = j, d
            if best is not None and bd <= GATE_PX:
                cx, cy, box, sc = dets[best]
                tr["frames"][fi] = (cx, cy, box, sc); tr["last"] = (cx, cy)
                used.add(best)
            else:
                tr["alive"] = False
        for j, (cx, cy, box, sc) in enumerate(dets):
            if j not in used:
                tracks.append(dict(frames={fi: (cx, cy, box, sc)}, last=(cx, cy), alive=True))
    return tracks


def face_seq(track, frame_paths):
    """Reproduce TalkNet's crop geometry exactly (demoTalkNet.crop_video, cropScale=0.40).

    This matters and was got wrong first time round. TalkNet does NOT feed the tight face box: it
    takes a 2.8*bs window around the box centre, deliberately offset DOWNWARD
    (y from centre-bs to centre+1.8*bs) so the mouth and chin sit well inside, resizes that to 224,
    and only then takes the centre 112. Feeding a tight box and centre-cropping it keeps just the
    middle of the face and can cut the mouth off entirely -- with which every track scored
    'not speaking' (all logits negative) on speech segments.
    """
    CS = 0.40
    idx = sorted(track["frames"])
    bs = np.array([max(b[3] - b[1], b[2] - b[0]) / 2.0
                   for _, _, b, _ in (track["frames"][i] for i in idx)])
    cx = np.array([track["frames"][i][0] for i in idx], float)
    cy = np.array([track["frames"][i][1] for i in idx], float)
    k = min(13, len(bs) if len(bs) % 2 else len(bs) - 1)
    if k >= 3:
        bs, cx, cy = medfilt(bs, k), medfilt(cx, k), medfilt(cy, k)
    out = []
    for j, fi in enumerate(idx):
        img = cv2.imread(frame_paths[fi])
        b = int(bs[j] * (1 + 2 * CS))
        if b < 4:
            return None
        pad = np.pad(img, ((b, b), (b, b), (0, 0)), "constant", constant_values=(110, 110))
        my, mx = cy[j] + b, cx[j] + b
        face = pad[int(my - bs[j]):int(my + bs[j] * (1 + 2 * CS)),
                   int(mx - bs[j] * (1 + CS)):int(mx + bs[j] * (1 + CS))]
        if face.size == 0:
            return None
        g = cv2.cvtColor(cv2.resize(face, (224, 224)), cv2.COLOR_BGR2GRAY)
        out.append(g[56:168, 56:168])
    return np.array(out)


def talknet_score(s, audio_feat, video_feat):
    """Mean per-frame talking score for one track, averaged over context durations."""
    n = min((audio_feat.shape[0] - audio_feat.shape[0] % 4) / 100.0, video_feat.shape[0] / 25.0)
    if n < 0.4:
        return None
    a = audio_feat[:int(round(n * 100)), :]
    v = video_feat[:int(round(n * 25)), :, :]
    allsc = []
    with torch.no_grad():
        for dur in DURATIONS:
            nb = int(math.ceil(n / dur)); sc = []
            for i in range(nb):
                ia = torch.FloatTensor(a[i * dur * 100:(i + 1) * dur * 100, :]).unsqueeze(0).cuda()
                iv = torch.FloatTensor(v[i * dur * 25:(i + 1) * dur * 25, :, :]).unsqueeze(0).cuda()
                if ia.shape[1] < 8 or iv.shape[1] < 2:
                    continue
                ea = s.model.forward_audio_frontend(ia)
                ev = s.model.forward_visual_frontend(iv)
                ea, ev = s.model.forward_cross_attention(ea, ev)
                out = s.model.forward_audio_visual_backend(ea, ev)
                sc.extend(s.lossAV.forward(out, labels=None))
            if sc:
                allsc.append(float(np.mean(sc)))
    return float(np.mean(allsc)) if allsc else None


def main():
    print("loading TalkNet ...")
    s = talkNet()
    s.loadParameters(os.path.join(HERE, "talknet_repo", "pretrain_TalkSet.model"))
    s.eval()

    rows = []
    for seg in select_speech_segments():
        tag, clip, split = seg["tag"], seg["clip"], seg["split"]
        t0, t1 = seg["win_t"]; f0, f1 = seg["win_f"]
        fps_paths = frames_25fps(clip, split, t0, t1, tag)
        per_frame, size = detect_faces(fps_paths)
        gt_az, _ = load_gt_window(clip, split, f0, f1)
        gt = np.asarray(gt_az)

        af = mfcc_16k(clip, split, t0, t1)
        tracks = link_tracks(per_frame, size[0])
        n_frames = len(fps_paths)
        scored = []
        for tr in tracks:
            if len(tr["frames"]) < MIN_TRACK * n_frames:
                continue
            vf = face_seq(tr, fps_paths)
            if vf is None:
                continue
            sc = talknet_score(s, af, vf)
            if sc is not None:
                scored.append((sc, tr))

        def gt_at(fi):
            gi = int(np.clip(round((fi / FPS) / 0.1), 0, len(gt) - 1))
            return float(gt[gi])

        def az(cx):
            return az_from_equirect_cx(cx / size[0], SIGN)

        e_top, e_asd, e_orc = [], [], []
        best_tr = max(scored, key=lambda x: x[0])[1] if scored else None
        for fi, dets in enumerate(per_frame):
            if not dets:
                continue
            g = gt_at(fi)
            cands = np.array([az(d[0]) for d in dets])
            e_top.append(abs(float(circ(cands[int(np.argmax([d[3] for d in dets]))], g))))
            e_orc.append(float(np.min(np.abs(circ(cands, g)))))
            if best_tr is not None and fi in best_tr["frames"]:
                e_asd.append(abs(float(circ(az(best_tr["frames"][fi][0]), g))))
            else:
                e_asd.append(e_top[-1])          # fall back to top-1 where the track is absent
        if len(e_top) < 5:
            print(f"  {tag}: too few face-detection frames ({len(e_top)})"); continue

        med_face = float(np.median([d[2][3] - d[2][1] for fr in per_frame for d in fr])) \
            if any(per_frame) else 0.0
        rows.append(dict(tag=tag, n=len(e_top), n_tracks=len(scored),
                         top1=round(float(np.median(e_top)), 2),
                         asd=round(float(np.median(e_asd)), 2),
                         oracle=round(float(np.median(e_orc)), 2),
                         best_score=round(max(x[0] for x in scored), 3) if scored else None,
                         med_face_px=round(med_face, 1),
                         cover=round(len(best_tr["frames"]) / n_frames, 2) if best_tr else 0.0))
        print(f"  {tag:30s} n{len(e_top):4d} tracks{len(scored):3d}  "
              f"top1 {rows[-1]['top1']:6.1f}  ASD {rows[-1]['asd']:6.1f}  "
              f"orc {rows[-1]['oracle']:5.1f}  face {med_face:4.0f}px  cover {rows[-1]['cover']:.2f}")

    def agg(k):
        v = np.array([r[k] for r in rows], float)
        return dict(n=len(v), median=round(float(np.median(v)), 1), mean=round(float(v.mean()), 1))

    summary = {k: agg(k) for k in ("top1", "asd", "oracle")}
    wins = sum(1 for r in rows if r["asd"] < r["top1"])
    loss = sum(1 for r in rows if r["asd"] > r["top1"])
    print("\n=== E5-B SUMMARY (per-segment frame median; FACE candidates, 25 fps) ===")
    for k, d in summary.items():
        print(f"  {k:8s} n{d['n']:3d}  median {d['median']:6.1f}  mean {d['mean']:6.1f}")
    print(f"\n  win/loss vs top-1: {wins} better, {loss} worse, {len(rows)-wins-loss} tied")

    json.dump(dict(fps=FPS, thr=THR, sign=SIGN, prompt=FACE_PROMPT,
                   statistic="per-segment frame median; FACE candidate space",
                   note="NOT interchangeable with deployed person-box numbers; rule-vs-rule only",
                   summary=summary, win=wins, loss=loss, rows=rows), open(OUT, "w"), indent=1)
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
