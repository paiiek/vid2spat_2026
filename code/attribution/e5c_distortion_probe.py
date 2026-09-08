"""How much equirect distortion do these faces actually suffer?

Re-projection corrects distortion, not resolution. Near the equator an equirect crop is already
close to rectilinear, so the correction is small; the stretch grows with |elevation|. Measure it
before building anything, so the prediction is fixed in advance.

Horizontal stretch factor at elevation phi is 1/cos(phi): an equirect crop is that much wider in
angle than a rectilinear one of the same pixel width.
"""
import sys, json, numpy as np
for p in ('.', '../E4_param_method', '../V1b_phase2', '../E2_detector_seeded'):
    sys.path.insert(0, p)
import e5b_asd_rerank as B

print('%-28s %8s %8s %9s %9s' % ('segment', 'medElev', 'maxElev', 'medStretch', 'maxStretch'))
allel = []
for seg in B.select_speech_segments():
    fp = B.frames_25fps(seg['clip'], seg['split'], *seg['win_t'], seg['tag'])
    per, size = B.detect_faces(fp[::5])          # every 5th frame is plenty for a distribution
    H = size[1]
    el = np.array([(0.5 - d[1] / H) * 180.0 for fr in per for d in fr])
    if el.size == 0:
        print('%-28s  no faces' % seg['tag'][:28]); continue
    allel.append(el)
    st = 1.0 / np.cos(np.radians(np.clip(np.abs(el), 0, 85)))
    print('%-28s %8.1f %8.1f %9.2f %9.2f'
          % (seg['tag'][:28], np.median(el), np.max(np.abs(el)), np.median(st), np.max(st)))
a = np.concatenate(allel)
s = 1.0 / np.cos(np.radians(np.clip(np.abs(a), 0, 85)))
print()
print('pooled |elevation| deg : median %.1f  p90 %.1f  max %.1f'
      % (np.median(np.abs(a)), np.percentile(np.abs(a), 90), np.abs(a).max()))
print('pooled stretch 1/cos   : median %.2fx p90 %.2fx max %.2fx'
      % (np.median(s), np.percentile(s, 90), s.max()))
print()
print('rule of thumb: <1.15x is mild (re-projection buys little); >1.5x is severe')
