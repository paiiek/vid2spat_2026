"""E5-G — when ASD HAS an opinion, is it right? Separates model quality from track coverage.

E5-F removed the harmful coverage filter and ASD stopped losing (6 better / 0 worse) but gained
only 0.1 deg. The reason is visible in the coverage column: the winning track covers 8-20% of
frames, so ~85% of the reported error is the top-1 FALLBACK, not ASD.

So score two things separately:
  covered   : error on the frames the chosen track actually spans   <- what ASD decides
  fallback  : error on the remaining frames                          <- what top-1 decides
If `covered` is small and `fallback` is large, the bottleneck is TRACKING, not the ASD model.
"""
import sys, os, json
import numpy as np
sys.path.insert(0, '.')
sys.path.insert(0, 'talknet_repo')
import e5b_asd_rerank as B
from talkNet import talkNet

B.MIN_TRACK = 0.05
s = talkNet(); s.loadParameters('talknet_repo/pretrain_TalkSet.model'); s.eval()

print('%-26s %6s %9s %10s %10s %9s' %
      ('segment', 'cover', 'ASD_cov', 'fallback', 'top1_all', 'oracle'))
rows = []
for seg in B.select_speech_segments():
    tag = seg['tag']; t0, t1 = seg['win_t']; f0, f1 = seg['win_f']
    fps = B.frames_25fps(seg['clip'], seg['split'], t0, t1, tag)
    per, size = B.detect_faces(fps); W, H = size
    gt = np.asarray(B.load_gt_window(seg['clip'], seg['split'], f0, f1)[0])
    af = B.mfcc_16k(seg['clip'], seg['split'], t0, t1)
    n = len(fps)
    sc = []
    for tr in B.link_tracks(per, W):
        if len(tr['frames']) < B.MIN_TRACK * n:
            continue
        vf = B.face_seq(tr, fps)
        if vf is None:
            continue
        v = B.talknet_score(s, af, vf)
        if v is not None:
            sc.append((v, tr))
    if not sc:
        print('%-26s  no scored tracks' % tag[:26]); continue
    best = max(sc, key=lambda x: x[0])[1]

    def gt_at(fi):
        return float(gt[int(np.clip(round((fi / B.FPS) / 0.1), 0, len(gt) - 1))])

    def az_of(cx):
        return B.az_from_equirect_cx(cx / W, B.SIGN)

    cov, fb, top, orc = [], [], [], []
    for fi, dets in enumerate(per):
        if not dets:
            continue
        g = gt_at(fi)
        cands = np.array([az_of(d[0]) for d in dets])
        t1e = abs(float(B.circ(cands[int(np.argmax([d[3] for d in dets]))], g)))
        top.append(t1e)
        orc.append(float(np.min(np.abs(B.circ(cands, g)))))
        if fi in best['frames']:
            cov.append(abs(float(B.circ(az_of(best['frames'][fi][0]), g))))
        else:
            fb.append(t1e)
    r = dict(tag=tag, cover=round(len(cov) / max(1, len(top)), 2),
             asd_covered=round(float(np.median(cov)), 1) if cov else None,
             fallback=round(float(np.median(fb)), 1) if fb else None,
             top1_all=round(float(np.median(top)), 1),
             oracle=round(float(np.median(orc)), 1))
    rows.append(r)
    print('%-26s %6.2f %9s %10s %10.1f %9.1f' %
          (tag[:26], r['cover'], str(r['asd_covered']), str(r['fallback']),
           r['top1_all'], r['oracle']))

cv = [r['asd_covered'] for r in rows if r['asd_covered'] is not None]
fbv = [r['fallback'] for r in rows if r['fallback'] is not None]
print('\n  median over segments: ASD-on-covered %.1f | fallback %.1f | top1-all %.1f | oracle %.1f'
      % (np.median(cv), np.median(fbv),
         np.median([r['top1_all'] for r in rows]), np.median([r['oracle'] for r in rows])))
print('  mean coverage of the chosen track: %.2f' % np.mean([r['cover'] for r in rows]))
json.dump(rows, open('e5g_coverage.json', 'w'), indent=1)
print('\nwrote e5g_coverage.json')
