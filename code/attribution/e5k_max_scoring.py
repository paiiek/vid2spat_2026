"""E5-K — identity propagation with best-evidence (max) track scoring instead of mean.

Registered in E5K_PREREGISTRATION_2026-08-15.md, committed before this ran. One run, no second
configuration. The ONLY change from E5-I is inside talknet_score: return the max over context
durations rather than their mean. Everything else -- AZ_GATE, PATIENCE5, MIN_TRACK, both linkers,
the deployed candidate space -- is identical.
"""
from __future__ import annotations
import os, sys, json, math
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.join(HERE, "talknet_repo"), os.path.join(HERE, "..", "E4_param_method"),
          os.path.join(HERE, "..", "V1b_phase2"), os.path.join(HERE, "..", "E2_detector_seeded")):
    sys.path.insert(0, p)

import torch                                                       # noqa: E402
import e5b_asd_rerank as B                                         # noqa: E402
import e5h_gap_tracking as H                                       # noqa: E402
import e5i_identity_propagation as I                               # noqa: E402
import e5i2_deployed_space as D                                    # noqa: E402
from talkNet import talkNet                                        # noqa: E402

OUT = os.path.join(HERE, "e5k_max_scoring.json")
FACES = os.path.join(HERE, "e5k_face_tracks.json")


def talknet_score_max(s, audio_feat, video_feat):
    """Identical to B.talknet_score except the final aggregation: max, not mean."""
    n = min((audio_feat.shape[0] - audio_feat.shape[0] % 4) / 100.0, video_feat.shape[0] / 25.0)
    if n < 0.4:
        return None
    a = audio_feat[:int(round(n * 100)), :]
    v = video_feat[:int(round(n * 25)), :, :]
    allsc = []
    with torch.no_grad():
        for dur in B.DURATIONS:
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
                allsc.append(float(np.max(sc)))          # <-- best block, not the mean block
    return float(np.max(allsc)) if allsc else None       # <-- best duration, not the mean duration


def main():
    B.talknet_score = talknet_score_max                  # the single registered change
    net = talkNet()
    net.loadParameters(os.path.join(HERE, "talknet_repo", "pretrain_TalkSet.model"))
    net.eval()

    import e5_reproduce_candidates as REP
    segs = {s["tag"]: s for s in B.select_speech_segments()}
    for s in REP.nonspeech_segments():
        segs.setdefault(s["tag"], s)

    faces = {}
    for tag, seg in segs.items():
        try:
            stage = I.face_stage(seg)
        except Exception as ex:
            print(f"  {tag}: face stage failed {repr(ex)[:70]}"); continue
        rec = {}
        for lname, linker in (("strict", B.link_tracks), ("gap", H.link_tracks_gap)):
            fx, cf = I.best_face_track(stage, net, linker)
            rec[lname] = dict(cover=cf, x={str(k): v for k, v in (fx or {}).items()})
        faces[tag] = rec
        print(f"  {tag:30s} strict {rec['strict']['cover']:.2f}  gap {rec['gap']['cover']:.2f}")
        json.dump(faces, open(FACES, "w"))

    dep = json.load(open(D.DEPLOYED))
    rows_all = [dict(r, set="speech") for r in dep["rows_speech"]] + \
               [dict(r, set="nonspeech") for r in dep["rows_nonspeech"]]
    out = {}
    for lname in ("strict", "gap"):
        rows = []
        for r in rows_all:
            sc = D.score(r, faces.get(r["tag"], {}).get(lname))
            if sc is None:
                print(f"  {r['tag']}: skipped"); continue
            rows.append(sc)
        out[lname] = dict(
            speech=D.summarise([x for x in rows if x["set"] == "speech"], f"SPEECH ({lname})"),
            nonspeech=D.summarise([x for x in rows if x["set"] != "speech"],
                                  f"NON-SPEECH ({lname})"),
            rows=rows)
    json.dump(dict(change="talknet_score: max over blocks/durations instead of mean",
                   preregistration="E5K_PREREGISTRATION_2026-08-15.md",
                   space="deployed candidate azimuths", **out), open(OUT, "w"), indent=1)
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
