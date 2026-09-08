"""E5-A — does a LEARNED audio-visual embedding recover any of the attribution gap?

The lever both E4-R (geometric rules) and E4-AV (training-free synchrony) named, and neither
tested. Gate and expectations are fixed in E5_PREREGISTRATION.md, written before any result.

RULE
    Per frame, score every detector candidate by cosine similarity between
      - ImageBind's AUDIO embedding of the segment's W (omni) channel, and
      - ImageBind's VISION embedding of that candidate's crop,
    and select the best. Read its azimuth through the SAME fixed pixel->angle map.
    Only the selection rule changes; candidate sets, detector, threshold, fps, sign are the
    deployed ones (reproduced in e5_candidates.json).

NON-CIRCULARITY
    * Audio is the W channel only. W is omnidirectional and carries no direction, so the azimuth
      being predicted cannot leak into the score.
    * The scorer sees crop pixels and audio. It never sees a box coordinate, so it cannot learn
      "centre = correct".
    * No mocap in the selection path; mocap appears only in scoring and in the oracle ceiling.
    * Nothing is fitted. One fixed configuration for every class.

STATISTIC (non-negotiable, see E4_STATISTIC_RECONCILIATION_2026-08-07.md)
    Per segment: MEDIAN over frames. Then median/mean over segments. A frame mean inflates
    everything on this right-skewed distribution.

CONTROLS (pre-registered; a positive is not believable without them)
    mismatch : re-score with audio from a DIFFERENT segment. If the ranking barely moves, the
               score is reading crop size/centrality, not correspondence.
    winloss  : per-segment better/worse counts vs top-1, not just aggregates.
    corr     : correlation between the chosen candidate's score and the resulting error. E4-AV's
               cue was ANTI-predictive (+0.288); a real signal must be negative.
"""
from __future__ import annotations
import os, sys, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "imagebind_repo"))
sys.path.insert(0, os.path.join(HERE, "..", "E4_param_method"))
sys.path.insert(0, os.path.join(HERE, "..", "V1b_phase2"))

import e5_compat  # noqa: F401,E402  (torchvision/pytorchvideo shim; must precede imagebind)
import torch                                                    # noqa: E402
import soundfile as sf                                          # noqa: E402
from PIL import Image                                           # noqa: E402
from imagebind.models import imagebind_model                    # noqa: E402
from imagebind.models.imagebind_model import ModalityType       # noqa: E402
from imagebind import data as ib_data                           # noqa: E402

FOA_DIR = "<ROOT>/mmhoa/data/starss23/foa_dev"
CAND = os.path.join(HERE, "e5_candidates.json")
OUT = os.path.join(HERE, "e5_imagebind.json")
DEV = "cuda"
PAD = 0.10          # fractional box padding before cropping; fixed, not tuned
MIN_PX = 16         # skip degenerate crops


def circ(a, b):
    return (np.asarray(a) - np.asarray(b) + 180.0) % 360.0 - 180.0


def window_times():
    """tag -> (t0, t1). e5_candidates.json does not persist win_t, so recover it from the same
    segment definitions the reproduction used. Read-only; no re-detection."""
    sys.path.insert(0, os.path.join(HERE, "..", "E2_detector_seeded"))
    import e5_reproduce_candidates as REP
    from equirect_param_doa_speech import select_speech_segments
    m = {}
    for s in REP.nonspeech_segments() + select_speech_segments():
        m[s["tag"]] = tuple(s["win_t"])
    return m


def load_w(clip, split, t0, t1):
    """Real recorded W (omni) channel for the window. Direction-free by construction."""
    p = os.path.join(FOA_DIR, split, clip + ".wav")
    sr = sf.info(p).samplerate
    a, _ = sf.read(p, start=int(t0 * sr), stop=int(t1 * sr), always_2d=True)
    return a[:, 0].astype(np.float32), sr


def audio_embed(model, w, sr, tmp):
    sf.write(tmp, w, sr)
    with torch.no_grad():
        e = model({ModalityType.AUDIO: ib_data.load_and_transform_audio_data([tmp], DEV)})
    v = e[ModalityType.AUDIO][0]
    return v / v.norm()


def crop_embeds(model, frames_meta, tmpdir):
    """Embed every candidate crop of every frame. Returns list-of-lists of unit vectors."""
    paths, index = [], []
    for fi, f in enumerate(frames_meta):
        img = Image.open(os.path.join(HERE, f["frame"])).convert("RGB")
        W, H = img.size
        for ci, c in enumerate(f["cand"]):
            x0, y0, x1, y1 = c["box"]
            dw, dh = (x1 - x0) * PAD, (y1 - y0) * PAD
            box = (max(0, x0 - dw), max(0, y0 - dh), min(W, x1 + dw), min(H, y1 + dh))
            if box[2] - box[0] < MIN_PX or box[3] - box[1] < MIN_PX:
                continue
            p = os.path.join(tmpdir, f"c_{fi:04d}_{ci:03d}.jpg")
            img.crop(box).resize((224, 224)).save(p, quality=92)
            paths.append(p); index.append((fi, ci))
    embs = {}
    B = 64
    for s in range(0, len(paths), B):
        chunk = paths[s:s + B]
        with torch.no_grad():
            e = model({ModalityType.VISION: ib_data.load_and_transform_vision_data(chunk, DEV)})
        v = e[ModalityType.VISION]
        v = v / v.norm(dim=-1, keepdim=True)
        for k, (fi, ci) in enumerate(index[s:s + B]):
            embs[(fi, ci)] = v[k]
    for p in paths:
        os.remove(p)
    return embs


def seg_errors(frames_meta, pick):
    """pick(fi, frame) -> candidate index. Returns per-frame abs errors."""
    out = []
    for fi, f in enumerate(frames_meta):
        ci = pick(fi, f)
        out.append(abs(float(circ(f["cand"][ci]["az"], f["gt_az"]))))
    return np.array(out)


def main():
    cand = json.load(open(CAND))
    rows_in = cand["rows"]
    wt = window_times()
    for r in rows_in:
        r["win_t"] = wt.get(r["tag"])
    rows_in = [r for r in rows_in if r["win_t"]]
    print(f"segments with a recoverable window: {len(rows_in)}/{len(cand['rows'])}")
    tmpdir = os.path.join(HERE, "_tmp_crops"); os.makedirs(tmpdir, exist_ok=True)
    tmpwav = os.path.join(tmpdir, "seg.wav")

    print("loading ImageBind ...")
    model = imagebind_model.imagebind_huge(pretrained=True).eval().to(DEV)

    # a fixed, arbitrary donor for the mismatch control: the NEXT segment in the list
    rows_out = []
    for si, r in enumerate(rows_in):
        fm = r["frames"]
        w, sr = load_w(r["clip"], r["split"], *r["win_t"])
        a_emb = audio_embed(model, w, sr, tmpwav)

        donor = rows_in[(si + 1) % len(rows_in)]
        wd, srd = load_w(donor["clip"], donor["split"], *donor["win_t"])
        d_emb = audio_embed(model, wd, srd, tmpwav)

        embs = crop_embeds(model, fm, tmpdir)

        def best(fi, f, q):
            sims = [(float(q @ embs[(fi, ci)]) if (fi, ci) in embs else -1e9)
                    for ci in range(len(f["cand"]))]
            return int(np.argmax(sims)), max(sims)

        e_top = seg_errors(fm, lambda fi, f: f["top_idx"])
        e_ib = seg_errors(fm, lambda fi, f: best(fi, f, a_emb)[0])
        e_mm = seg_errors(fm, lambda fi, f: best(fi, f, d_emb)[0])
        e_orc = np.array([float(np.min(np.abs(circ([c["az"] for c in f["cand"]], f["gt_az"]))))
                          for f in fm])
        agree_mm = float(np.mean([best(fi, f, a_emb)[0] == best(fi, f, d_emb)[0]
                                  for fi, f in enumerate(fm)]))
        scores = np.array([best(fi, f, a_emb)[1] for fi, f in enumerate(fm)])

        rows_out.append(dict(
            tag=r["tag"], cls=r["cls"], set=r["set"], n=len(fm),
            top1=round(float(np.median(e_top)), 2),
            imagebind=round(float(np.median(e_ib)), 2),
            mismatch=round(float(np.median(e_mm)), 2),
            oracle=round(float(np.median(e_orc)), 2),
            mismatch_agreement=round(agree_mm, 3),
            mean_score=round(float(scores.mean()), 4)))
        print(f"  {r['tag']:32s} top1 {rows_out[-1]['top1']:6.1f}  "
              f"IB {rows_out[-1]['imagebind']:6.1f}  mm {rows_out[-1]['mismatch']:6.1f}  "
              f"orc {rows_out[-1]['oracle']:5.1f}  mm-agree {agree_mm:.2f}")

    def agg(key, rows):
        v = np.array([x[key] for x in rows], float)
        return dict(n=len(v), median=round(float(np.median(v)), 1), mean=round(float(v.mean()), 1))

    groups = {"pooled": rows_out}
    for g in sorted({x["set"] for x in rows_out}):
        groups[g] = [x for x in rows_out if x["set"] == g]
    summary = {g: {k: agg(k, rr) for k in ("top1", "imagebind", "mismatch", "oracle")}
               for g, rr in groups.items()}

    wins = sum(1 for x in rows_out if x["imagebind"] < x["top1"])
    loss = sum(1 for x in rows_out if x["imagebind"] > x["top1"])
    corr = float(np.corrcoef([x["mean_score"] for x in rows_out],
                             [x["imagebind"] for x in rows_out])[0, 1]) if len(rows_out) > 2 else float("nan")

    print("\n=== SUMMARY (per-segment frame MEDIAN, then median/mean over segments) ===")
    for g, d in summary.items():
        print(f"  {g:10s} n{d['top1']['n']:3d} | top1 {d['top1']['median']:6.1f}/{d['top1']['mean']:6.1f}"
              f" | IB {d['imagebind']['median']:6.1f}/{d['imagebind']['mean']:6.1f}"
              f" | mismatch {d['mismatch']['median']:6.1f}"
              f" | oracle {d['oracle']['median']:5.1f}/{d['oracle']['mean']:5.1f}")
    print(f"\n  win/loss vs top-1: {wins} better, {loss} worse, {len(rows_out)-wins-loss} tied")
    print(f"  corr(chosen score, error) = {corr:+.3f}   (E4-AV's cue was +0.288 = anti-predictive)")

    json.dump(dict(pad=PAD, statistic="per-segment frame median",
                   controls=dict(win=wins, loss=loss, score_error_corr=corr),
                   summary=summary, rows=rows_out), open(OUT, "w"), indent=1)
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
