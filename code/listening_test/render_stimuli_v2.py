"""Re-render every listening-test stimulus through the parametric binaural decoder. Version 2.

Same 8 clips, same 5 conditions, same 5 s windows, same loudness matching and the same key format
as `render_stimuli.py`. The one change is the FOA -> binaural stage: `foa_binaural_v2`'s
DirAC-style renderer replaces the first-order 24-speaker ring, because the ring is what the
2026-08 test failed on (`T1_RESULTS_2026-09-02.md`).

Writes stimuli/, key.json, manifest.json -- the 2026-08 set is archived under v1_2026-08/
(audio + its manifest) so the failed run stays reproducible. key.json is byte-identical to v1:
the clips, conditions and true azimuths did not change, only the decoder. The presentation order is reshuffled under a new seed: the old
order was published to listeners who have already heard these clips.
"""
from __future__ import annotations
import os, sys, json
import numpy as np
import soundfile as sf
import pyloudnorm as pyln

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("V1C_FOA_DIR", "<ROOT>/mmhoa/icassp2027/spike_week12/V1c_omniaudio/foa")
from render_stimuli import CLIPS, CONDS, SR, load_acn, to_sr, lufs_norm, fade, true_az  # noqa
from foa_binaural_v2 import foa_to_binaural_dirac                                        # noqa

STIM = os.path.join(HERE, "stimuli")
SEED = 20260902


def main():
    os.makedirs(STIM, exist_ok=True)
    meter = pyln.Meter(SR)
    key = {}
    sid = 0
    rng = np.random.default_rng(SEED)
    for (tag, split, clip, wt, kind) in CLIPS:
        taz = true_az(split, clip, wt)
        for cond in CONDS:
            sid += 1
            code = f"S{sid:02d}"
            foa, sr = load_acn(tag, split, clip, wt, cond)
            foa = to_sr(foa, sr)
            if cond == "mono":
                w = foa[0]
                b = np.stack([w, w])                    # diotic W: the no-direction anchor
            else:
                b = foa_to_binaural_dirac(foa, SR)
            b = lufs_norm(b.astype(np.float64), meter)
            b = fade(b, SR)
            sf.write(os.path.join(STIM, code + ".wav"), b.T.astype(np.float32), SR)
            key[code] = dict(clip=tag, kind=kind, condition=cond, true_az_start=taz[0],
                             true_az_mid=taz[1], true_az_end=taz[2])
            print(f"  {code}  {tag:26s} {cond:8s} kind={kind}")
    json.dump(key, open(os.path.join(HERE, "key.json"), "w"), indent=2)
    json.dump(dict(n_stim=sid, conditions=CONDS, renderer="foa_binaural_v2.dirac", seed=SEED,
                   presentation_order=[f"S{i:02d}" for i in rng.permutation(np.arange(1, sid + 1))],
                   instants=["start (0 s)", "mid (2.5 s)", "end (5 s)"],
                   note="Per listener, RESHUFFLE presentation_order (seed by listener id). Catch "
                        "trials ~1/3 and ~2/3 through. Practice = P1/P2 from render_practice.py, "
                        "re-rendered with the same v2 decoder. Never practise on a main-set GT."),
              open(os.path.join(HERE, "manifest.json"), "w"), indent=2)
    # catch trials: hard-panned noise, rendered through the same chain
    for csign, nm in [(+90, "CATCH_left"), (-90, "CATCH_right")]:
        r2 = np.random.default_rng(abs(csign))
        s = r2.standard_normal(SR * 3)
        a = np.radians(csign)
        foa = np.stack([s, s * np.sin(a), s * 0.0, s * np.cos(a)])
        b = fade(lufs_norm(foa_to_binaural_dirac(foa, SR).astype(np.float64), meter), SR)
        sf.write(os.path.join(STIM, nm + ".wav"), b.T.astype(np.float32), SR)
    print(f"\n{sid} stimuli + 2 catch -> stimuli/ ; key.json + manifest.json")


if __name__ == "__main__":
    main()
