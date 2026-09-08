"""E5-I — ASD decides WHO, the person track carries WHERE.

THE GAP THIS FILLS
    E5-F and E5-H already ran the obvious full-coverage arm: use ASD where its face track exists,
    fall back to top-1 elsewhere. Both are null (41.7 / 41.9 vs top-1 41.9) for one reason -- the
    chosen face track spans only ~24% of frames, so the fallback writes ~three quarters of the
    answer. E5-G showed the model itself is fine there: 4.5 deg on covered frames vs a 3.8 oracle.

    But the paper's own recall figure says a correct PERSON box is present in 96% of frames, while
    a trackable FACE is present in ~24%. So ASD does not have to be present on a frame to decide
    it. It only has to identify WHICH PERSON on the frames where it does see a face; the person
    candidate track can carry that identity through the frames where the face is turned away.

    That combination -- identify in face space, propagate in person space -- has not been run.

WHY IT IS THE ARM THAT COULD MOVE THE PAPER
    E5-B/F/G/H all score in FACE candidate space and are explicitly NOT interchangeable with the
    deployed numbers. E5-I scores in the DEPLOYED person-candidate space (the same cached forward
    pass the oracle decomposition uses), so its number is directly comparable to the paper's
    42.4 deg speech / 10.0 deg non-speech top-1.

NON-CIRCULARITY
    Audio into TalkNet is the W (omni) channel only. Selection never sees mocap. GT is used solely
    to score, exactly as in E4/E5. Candidate sets and boxes are the cached deployed forward pass
    (e5_candidates.json), not re-detected here.

HYPERPARAMETERS -- FIXED A PRIORI, NOT SWEPT
    AZ_GATE   = 30 deg. Not a new number: the paper already calls a candidate correct at 30 deg,
                and the speech population is selected at span >= 30 deg. Used both for anchoring a
                face to a person candidate and for linking person candidates across frames.
    PATIENCE5 = 2 frames at 5 fps (0.4 s), the 5 fps analogue of E5-H's a-priori 0.5 s.
    Both face linkers from E5-B (strict) and E5-H (gap-tolerant) are run and BOTH are reported, as
    a robustness pair -- see E5GH_RECONCILIATION. Neither is selected on the result.

OUTPUT
    e5i_identity_propagation.json
"""
from __future__ import annotations
import os, sys, json, math
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.join(HERE, "talknet_repo"), os.path.join(HERE, "..", "E4_param_method"),
          os.path.join(HERE, "..", "V1b_phase2"), os.path.join(HERE, "..", "E2_detector_seeded")):
    sys.path.insert(0, p)

import e5b_asd_rerank as B                                        # noqa: E402
import e5h_gap_tracking as H                                      # noqa: E402
from talkNet import talkNet                                       # noqa: E402

AZ_GATE = 30.0          # deg; a priori, the paper's own correctness radius
PATIENCE5 = 2           # frames at 5 fps (0.4 s)
CAND_FPS = 5.0          # the cached deployed candidates are 5 fps
MIN_TRACK = 0.05        # from E5-E; 0.30 demonstrably discarded correct faces
CAND = os.path.join(HERE, "e5_candidates.json")
OUT = os.path.join(HERE, "e5i_identity_propagation.json")


def circd(a, b):
    return (a - b + 180.0) % 360.0 - 180.0


def face_stage(seg):
    """One detector forward pass per segment, shared by both linkers (they are the only thing
    that differs, so re-detecting per linker would burn the GPU for identical boxes)."""
    tag, t0, t1 = seg["tag"], seg["win_t"][0], seg["win_t"][1]
    fps = B.frames_25fps(seg["clip"], seg["split"], t0, t1, tag)
    per, size = B.detect_faces(fps)
    af = B.mfcc_16k(seg["clip"], seg["split"], t0, t1)
    return fps, per, size[0], af


def best_face_track(stage, s, linker):
    """TalkNet over one linker's tracks -> the highest-scoring track as {frame_idx: cx_frac}."""
    fps, per, W, af = stage
    n = len(fps)
    scored = []
    for tr in linker(per, W):
        if len(tr["frames"]) < MIN_TRACK * n:
            continue
        vf = B.face_seq(tr, fps)
        if vf is None:
            continue
        v = B.talknet_score(s, af, vf)
        if v is not None:
            scored.append((v, tr))
    if not scored:
        return None, 0.0
    best = max(scored, key=lambda x: x[0])[1]
    return ({fi: best["frames"][fi][0] / W for fi in best["frames"]},
            len(best["frames"]) / max(1, n))


def link_person_tracks(frames):
    """Link the cached 5 fps person candidates by azimuth, tolerating PATIENCE5 missed frames.

    frames: list of per-frame dicts with 'cand' = [{'az':..., 'score':...}, ...]
    returns: list of tracks, each {frame_index: candidate_index}
    """
    tracks = []
    for fi, fr in enumerate(frames):
        cands = fr["cand"]
        used = set()
        for tr in tracks:
            if tr["missed"] > PATIENCE5:
                continue
            best, bd = None, 1e9
            for j, c in enumerate(cands):
                if j in used:
                    continue
                d = abs(circd(c["az"], tr["last_az"]))
                if d < bd:
                    best, bd = j, d
            if best is not None and bd <= AZ_GATE * (1 + tr["missed"]):
                tr["frames"][fi] = best
                tr["last_az"] = cands[best]["az"]
                tr["missed"] = 0
                used.add(best)
            else:
                tr["missed"] += 1
        for j, c in enumerate(cands):
            if j not in used:
                tracks.append(dict(frames={fi: j}, last_az=c["az"], missed=0))
    return tracks


def run_segment(row, face_x, cover_face):
    """Score one segment in the DEPLOYED person-candidate space."""
    # The cached file SKIPS frames with no detections, so list position is not time. Recover the
    # true 5 fps index from the frame filename (ffmpeg's 1-based %05d), because the face track is
    # indexed by time and a mis-aligned anchor would silently point at the wrong person.
    frames = []
    for f in row["frames"]:
        if not f.get("cand"):
            continue
        idx = int(os.path.splitext(os.path.basename(f["frame"]))[0]) - 1
        frames.append((idx, f))
    if len(frames) < 5:
        return None
    tracks = link_person_tracks([f for _, f in frames])

    # anchor: on frames where the ASD face track exists, which person candidate is that face in?
    anchors = {}                                        # position in `frames` -> candidate_idx
    for k, (fi, fr) in enumerate(frames):
        f25 = int(round((fi / CAND_FPS) * B.FPS))       # cached candidates are 5 fps, faces 25
        if face_x is None or f25 not in face_x:
            continue
        az_face = B.az_from_equirect_cx(face_x[f25], B.SIGN)
        d = [abs(circd(c["az"], az_face)) for c in fr["cand"]]
        j = int(np.argmin(d))
        if d[j] <= AZ_GATE:
            anchors[k] = j

    # identity = the person track holding the most anchors
    ident, votes = None, 0
    for tr in tracks:
        v = sum(1 for fi, j in anchors.items() if tr["frames"].get(fi) == j)
        if v > votes:
            ident, votes = tr, v

    e_top, e_i, e_orc, ncov = [], [], [], 0
    for k, (fi, fr) in enumerate(frames):
        g = fr["gt_az"]
        az = np.array([c["az"] for c in fr["cand"]], float)
        top = abs(float(circd(az[fr["top_idx"]], g)))
        e_top.append(top)
        e_orc.append(float(np.min(np.abs(circd(az, g)))))
        if ident is not None and k in ident["frames"]:
            e_i.append(abs(float(circd(az[ident["frames"][k]], g)))); ncov += 1
        else:
            e_i.append(top)
    return dict(tag=row["tag"], set=row["set"], n=len(e_top),
                n_anchor=len(anchors), votes=votes,
                cover_face=round(cover_face, 2),
                cover_ident=round(ncov / len(e_top), 2),
                top1=round(float(np.median(e_top)), 1),
                e5i=round(float(np.median(e_i)), 1),
                oracle=round(float(np.median(e_orc)), 1))


def summarise(rows, label):
    if not rows:
        return None
    f = lambda k: np.array([r[k] for r in rows], float)          # noqa: E731
    w = sum(1 for r in rows if r["e5i"] < r["top1"] - 0.05)
    l = sum(1 for r in rows if r["e5i"] > r["top1"] + 0.05)
    print(f"\n=== {label}  (n={len(rows)}, per-segment frame median) ===")
    for k in ("top1", "e5i", "oracle"):
        print(f"  {k:8s} median {np.median(f(k)):6.1f}   mean {f(k).mean():6.1f}")
    print(f"  identity-track coverage {f('cover_ident').mean():.2f} "
          f"(face-track coverage {f('cover_face').mean():.2f})   win/loss {w}/{l}")
    return dict(n=len(rows), win=w, loss=l,
                cover_ident=round(float(f("cover_ident").mean()), 2),
                cover_face=round(float(f("cover_face").mean()), 2),
                **{k: dict(median=round(float(np.median(f(k))), 1),
                           mean=round(float(f(k).mean()), 1))
                   for k in ("top1", "e5i", "oracle")})


def main():
    cand = json.load(open(CAND))
    by_tag = {r["tag"]: r for r in cand["rows"]}
    segs = {s["tag"]: s for s in B.select_speech_segments()}
    import e5_reproduce_candidates as REP
    for s in REP.nonspeech_segments():
        segs.setdefault(s["tag"], s)

    print(f"AZ_GATE={AZ_GATE}  PATIENCE5={PATIENCE5}  MIN_TRACK={MIN_TRACK}")
    net = talkNet()
    net.loadParameters(os.path.join(HERE, "talknet_repo", "pretrain_TalkSet.model"))
    net.eval()

    LINKERS = (("strict", B.link_tracks), ("gap", H.link_tracks_gap))
    per_linker = {n: [] for n, _ in LINKERS}
    for tag, row in by_tag.items():
        seg = segs.get(tag)
        if seg is None:
            print(f"  {tag}: no segment record"); continue
        try:
            stage = face_stage(seg)
        except Exception as ex:
            print(f"  {tag}: face stage failed {repr(ex)[:70]}"); stage = None
        for lname, linker in LINKERS:
            fx, cf = (None, 0.0) if stage is None else best_face_track(stage, net, linker)
            r = run_segment(row, fx, cf)
            if r is None:
                print(f"  {tag}: too few candidate frames"); continue
            per_linker[lname].append(r)
            print(f"  [{r['set']:3s}|{lname:6s}] {tag:28s} anch{r['n_anchor']:4d} "
                  f"cov{r['cover_ident']:5.2f}  top1 {r['top1']:6.1f}  E5I {r['e5i']:6.1f}  "
                  f"orc {r['oracle']:5.1f}")

    out = {}
    for lname, rows in per_linker.items():
        out[lname] = dict(
            speech=summarise([r for r in rows if r["set"].startswith("sp")], f"SPEECH ({lname})"),
            nonspeech=summarise([r for r in rows if not r["set"].startswith("sp")],
                                f"NON-SPEECH ({lname})"),
            rows=rows)

    json.dump(dict(az_gate=AZ_GATE, patience5=PATIENCE5, min_track=MIN_TRACK,
                   space="deployed person candidates (e5_candidates.json forward pass)",
                   note="post-hoc relative to the Arm B pre-registration; hyperparameters fixed "
                        "a priori and not swept; both face linkers reported",
                   **out), open(OUT, "w"), indent=1)
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
