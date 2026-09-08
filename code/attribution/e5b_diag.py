"""E5-B diagnostic: are TalkNet's scores discriminative, and does ASD just re-pick top-1?

Separates a real negative from a broken integration. Reuses e5b_asd_rerank verbatim.
"""
import sys, numpy as np
sys.path.insert(0, '.')
import e5b_asd_rerank as B
from talkNet import talkNet

s = talkNet(); s.loadParameters('talknet_repo/pretrain_TalkSet.model'); s.eval()
print('%-26s %5s %8s %8s %8s %10s' % ('segment', 'ntrk', 'sMIN', 'sMAX', 'spread', 'same_as_top1'))
for seg in B.select_speech_segments():
    tag = seg['tag']; t0, t1 = seg['win_t']
    fp = B.frames_25fps(seg['clip'], seg['split'], t0, t1, tag)
    per, size = B.detect_faces(fp)
    af = B.mfcc_16k(seg['clip'], seg['split'], t0, t1)
    trs = B.link_tracks(per, size[0]); n = len(fp)
    sc = []
    for tr in trs:
        if len(tr['frames']) < B.MIN_TRACK * n:
            continue
        vf = B.face_seq(tr, fp)
        if vf is None:
            continue
        v = B.talknet_score(s, af, vf)
        if v is not None:
            sc.append((v, tr))
    if not sc:
        print('%-26s  no scored tracks' % tag[:26]); continue
    vals = [x[0] for x in sc]
    best = max(sc, key=lambda x: x[0])[1]
    same = []
    for fi, dets in enumerate(per):
        if not dets or fi not in best['frames']:
            continue
        ti = int(np.argmax([d[3] for d in dets]))
        same.append(abs(best['frames'][fi][0] - dets[ti][0]) < 1.0)
    print('%-26s %5d %8.2f %8.2f %8.2f %10.2f'
          % (tag[:26], len(sc), min(vals), max(vals), max(vals) - min(vals),
             np.mean(same) if same else -1))
