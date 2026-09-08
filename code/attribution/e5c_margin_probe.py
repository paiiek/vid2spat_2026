"""Is TalkNet's inter-track ranking stable? A 2.5%-pixel change flipped one segment 4.1 -> 110.7 deg.

Compares the two crop paths (equirect pixels vs rectilinear re-projection, corr 0.964) and reports
the score margin between the best and second-best track under each. A tiny margin means the
selection is a coin flip, not a decision.
"""
import sys, numpy as np
for p in ('.', '../E4_param_method', '../V1b_phase2', '../E2_detector_seeded', 'talknet_repo'):
    sys.path.insert(0, p)
import e5b_asd_rerank as B
import e5c_reproject_rerank as C
from talkNet import talkNet

s = talkNet(); s.loadParameters('talknet_repo/pretrain_TalkSet.model'); s.eval()
print('%-26s %8s %8s %9s %8s %8s %9s' %
      ('segment', 'eq_best', 'eq_2nd', 'eq_marg', 'rp_best', 'rp_2nd', 'rp_marg'))
flips = 0
for seg in B.select_speech_segments():
    fp = B.frames_25fps(seg['clip'], seg['split'], *seg['win_t'], seg['tag'])
    per, size = B.detect_faces(fp); W, H = size
    af = B.mfcc_16k(seg['clip'], seg['split'], *seg['win_t'])
    trs = [t for t in B.link_tracks(per, W) if len(t['frames']) >= B.MIN_TRACK * len(fp)]
    eq, rp = [], []
    for t in trs:
        a = B.face_seq(t, fp)
        b = C.face_seq_reproj(t, fp, W, H)
        va = B.talknet_score(s, af, a) if a is not None else None
        vb = B.talknet_score(s, af, b) if b is not None else None
        if va is not None and vb is not None:
            eq.append(va); rp.append(vb)
    if len(eq) < 2:
        print('%-26s  <2 scorable tracks' % seg['tag'][:26]); continue
    eq, rp = np.array(eq), np.array(rp)
    ea, ra = np.argsort(-eq), np.argsort(-rp)
    if ea[0] != ra[0]:
        flips += 1
    print('%-26s %8.2f %8.2f %9.2f %8.2f %8.2f %9.2f%s' %
          (seg['tag'][:26], eq[ea[0]], eq[ea[1]], eq[ea[0]] - eq[ea[1]],
           rp[ra[0]], rp[ra[1]], rp[ra[0]] - rp[ra[1]],
           '   <-- SELECTION FLIPPED' if ea[0] != ra[0] else ''))
print('\nselection flipped on %d of the scorable segments under a 2.5%% pixel change' % flips)
