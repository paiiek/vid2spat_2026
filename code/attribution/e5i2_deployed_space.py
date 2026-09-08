"""E5-I/2 — score identity propagation in the DEPLOYED candidate space.

WHY A SECOND PASS
    E5-I ran on `e5_candidates.json`, a re-detection kept only because E5 needed pixel boxes. That
    forward pass uses a different transformers build and is measurably WEAKER than the deployed one:
    on the two panorama-seam speech segments (`fold3_room4_mix001_645/_540`, GT azimuth ~179 deg)
    its candidate sets do not contain the source at all -- their ORACLE is 58.3 deg, against a
    deployed speech oracle of 6.5 deg median. No selection rule can win where the answer is absent,
    so E5-I was being scored partly on its input's defect.

    The deployed sets are stored per frame in `../E4_param_method/equirect_decomposition.json`
    (`cand_az`, `gt_az`) -- azimuths only, no boxes. Propagation and anchoring need only azimuths,
    so the arm can be re-scored there directly. Frame counts match e5_candidates row for row (21/21)
    and neither file skips frames, so the 5 fps indexing is aligned.

WHAT IS COMPARABLE AND WHAT IS NOT
    Baseline is the deployed `azmae_realised` -- the paper's 42.4 deg speech / 10.0 deg non-speech.
    Ceiling is the deployed `azmae_oracle`. Both are read from the file, not recomputed, so the arm
    is compared against exactly the numbers the paper prints.

    The deployed file does NOT persist which candidate was top-1 (that omission is why
    e5_reproduce_candidates.py exists), so this arm cannot fall back to top-1. It falls back to its
    own last known identity azimuth instead. That makes it a PURE propagation arm; where identity
    coverage is high (0.73-0.98 in E5-I) the difference is small, and it is stated rather than
    hidden.

    Face tracks come from `e5i_face_tracks.json`, cached by --faces so the GPU stage runs once.
    Both linkers are scored, as pre-declared.
"""
from __future__ import annotations
import os, sys, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.join(HERE, "talknet_repo"), os.path.join(HERE, "..", "E4_param_method"),
          os.path.join(HERE, "..", "V1b_phase2"), os.path.join(HERE, "..", "E2_detector_seeded")):
    sys.path.insert(0, p)

import e5i_identity_propagation as I                              # noqa: E402
import e5b_asd_rerank as B                                        # noqa: E402
import e5h_gap_tracking as H                                      # noqa: E402

DEPLOYED = os.path.join(HERE, "..", "E4_param_method", "equirect_decomposition.json")
FACES = os.path.join(HERE, "e5i_face_tracks.json")
OUT = os.path.join(HERE, "e5i2_deployed_space.json")


def cache_faces():
    """GPU stage: one detector pass per segment, best TalkNet track per linker, cached to disk."""
    from talkNet import talkNet
    import e5_reproduce_candidates as REP
    segs = {s["tag"]: s for s in B.select_speech_segments()}
    for s in REP.nonspeech_segments():
        segs.setdefault(s["tag"], s)
    net = talkNet()
    net.loadParameters(os.path.join(HERE, "talknet_repo", "pretrain_TalkSet.model"))
    net.eval()
    out = {}
    for tag, seg in segs.items():
        try:
            stage = I.face_stage(seg)
        except Exception as ex:
            print(f"  {tag}: face stage failed {repr(ex)[:70]}"); continue
        rec = {}
        for lname, linker in (("strict", B.link_tracks), ("gap", H.link_tracks_gap)):
            fx, cf = I.best_face_track(stage, net, linker)
            rec[lname] = dict(cover=cf, x={str(k): v for k, v in (fx or {}).items()})
            print(f"  {tag:30s} {lname:6s} cover {cf:.2f} n {len(fx or {})}")
        out[tag] = rec
        json.dump(out, open(FACES, "w"))
    print(f"wrote {FACES}")


def score(row, face):
    """Identity propagation on the deployed candidate azimuths."""
    cand = row["cand_az"]
    gt = row["gt_az"]
    frames = [(i, c) for i, c in enumerate(cand) if c]
    if len(frames) < 5:
        return None
    tracks = I.link_person_tracks([dict(cand=[dict(az=a) for a in c]) for _, c in frames])

    fx = {int(k): v for k, v in face["x"].items()} if face else {}
    anchors = {}
    for k, (fi, c) in enumerate(frames):
        f25 = int(round((fi / I.CAND_FPS) * B.FPS))
        if f25 not in fx:
            continue
        az_face = B.az_from_equirect_cx(fx[f25], B.SIGN)
        d = [abs(I.circd(a, az_face)) for a in c]
        j = int(np.argmin(d))
        if d[j] <= I.AZ_GATE:
            anchors[k] = j

    ident, votes = None, 0
    for tr in tracks:
        v = sum(1 for k, j in anchors.items() if tr["frames"].get(k) == j)
        if v > votes:
            ident, votes = tr, v

    err, ncov, last = [], 0, None
    for k, (fi, c) in enumerate(frames):
        az = np.array(c, float)
        g = gt[fi]
        if ident is not None and k in ident["frames"]:
            last = az[ident["frames"][k]]
            ncov += 1
        elif last is not None:                      # propagate the last identity azimuth
            j = int(np.argmin(np.abs(I.circd(az, last))))
            last = az[j]
        if last is None:                            # nothing decided yet: no opinion, skip frame
            continue
        err.append(abs(float(I.circd(last, g))))
    if not err:
        return None
    return dict(tag=row["tag"], set=row["set"], n=len(err), scored_of=len(frames),
                votes=votes, n_anchor=len(anchors),
                cover_ident=round(ncov / len(frames), 2),
                cover_face=round(face["cover"], 2) if face else 0.0,
                e5i2=round(float(np.median(err)), 1),
                deployed_top1=round(row["azmae_realised"], 1),
                deployed_oracle=round(row["azmae_oracle"], 1))


def summarise(rows, label):
    if not rows:
        return None
    f = lambda k: np.array([r[k] for r in rows], float)           # noqa: E731
    w = sum(1 for r in rows if r["e5i2"] < r["deployed_top1"] - 0.05)
    l = sum(1 for r in rows if r["e5i2"] > r["deployed_top1"] + 0.05)
    print(f"\n=== {label} (n={len(rows)}) ===")
    for k in ("deployed_top1", "e5i2", "deployed_oracle"):
        print(f"  {k:16s} median {np.median(f(k)):6.1f}   mean {f(k).mean():6.1f}")
    print(f"  identity coverage {f('cover_ident').mean():.2f}  "
          f"frames scored {int(f('n').sum())}/{int(f('scored_of').sum())}  win/loss {w}/{l}")
    return dict(n=len(rows), win=w, loss=l,
                cover_ident=round(float(f("cover_ident").mean()), 2),
                **{k: dict(median=round(float(np.median(f(k))), 1),
                           mean=round(float(f(k).mean()), 1))
                   for k in ("deployed_top1", "e5i2", "deployed_oracle")})


def main():
    if "--faces" in sys.argv:
        cache_faces()
        return
    dep = json.load(open(DEPLOYED))
    rows_all = [dict(r, set="speech") for r in dep["rows_speech"]] + \
               [dict(r, set="nonspeech") for r in dep["rows_nonspeech"]]
    faces = json.load(open(FACES))
    out = {}
    for lname in ("strict", "gap"):
        rows = []
        for r in rows_all:
            fa = faces.get(r["tag"], {}).get(lname)
            s = score(r, fa)
            if s is None:
                print(f"  {r['tag']}: skipped"); continue
            rows.append(s)
            print(f"  [{s['set'][:2]}|{lname:6s}] {s['tag']:28s} covI{s['cover_ident']:5.2f} "
                  f"top1 {s['deployed_top1']:6.1f}  E5I2 {s['e5i2']:6.1f}  orc "
                  f"{s['deployed_oracle']:5.1f}")
        out[lname] = dict(
            speech=summarise([r for r in rows if r["set"] == "speech"], f"SPEECH ({lname})"),
            nonspeech=summarise([r for r in rows if r["set"] != "speech"],
                                f"NON-SPEECH ({lname})"),
            rows=rows)
    json.dump(dict(space="deployed equirect_decomposition candidate azimuths",
                   fallback="last identity azimuth (deployed file does not persist top-1)",
                   az_gate=I.AZ_GATE, patience5=I.PATIENCE5, **out), open(OUT, "w"), indent=1)
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
