"""R2 step 1+2: build the all-class mover window list, and VERIFY (before any generation)
that the energy-weighted metric behaves on intermittent classes.

Step 1 (selection, deterministic): apply select_windows.py's filters with the CONT class
filter REMOVED -> selected_movers_allclass.json (+ new_tags_movers.txt for the batch scripts).

Step 2 (the pre-run check the ceiling doc demands): score the REAL STARSS23 FOA of each
selected window against mocap GT. No generator runs. This is the decoder floor per window.
If energy weighting really suppresses silent frames, the floor on intermittent classes
(footsteps/speech/door/tap) must not be materially worse than on the continuous-dominant
classes the paper already uses. If it IS worse, the widening is unsound and stops here.

Also reports, per window, the silence structure the doc worries about:
  w_top10  -- share of total energy weight in the top 10% of frames (concentration)
  frac_lo  -- fraction of frames below 1% of peak energy (near-silent)
"""
from __future__ import annotations
import json, os, sys
from pathlib import Path
import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
SPIKE = HERE.parent
sys.path.insert(0, str(SPIKE / "V1b_phase2"))
import pick_windows as PW          # noqa: E402
import scoring as SC               # noqa: E402

INV = json.load(open(SPIKE / "V1b_starss23/results/single_source_inventory.json"))["segments"]
VIDEO = Path("<ROOT>/mmhoa/data/starss23/video_dev")
FOA = Path("<ROOT>/mmhoa/data/starss23/foa_dev")
CONT = {5, 8, 9}
MOVE_SPAN, MIN_DUR, SPAN_CAP = 20.0, 5.0, PW.SPAN_CAP

have = set()
for sp in sorted(os.listdir(VIDEO)):
    d = VIDEO / sp
    if d.is_dir():
        have |= {(sp, f[:-4]) for f in os.listdir(d) if f.endswith(".mp4")}


def build(s):
    az, el = PW.seg_az(s["clip"], s["split"], s["f_start"], s["f_end"])
    wf0, wf1, span = PW.best_window(az, s["f_start"])
    wa, we = PW.seg_az(s["clip"], s["split"], wf0, wf1)
    return dict(
        tag=f"{s['clip']}_{int(wf0)}", clip=s["clip"], split=s["split"], source=s["source"],
        classes=s["classes"], class_names=[PW.CLS.get(x, str(x)) for x in s["classes"]],
        cont=bool(set(s["classes"]) & CONT),
        seg_f=[s["f_start"], s["f_end"]], win_f=[int(wf0), int(wf1)],
        win_t=[round(wf0 * PW.FRAME_S, 2), round((wf1 + 1) * PW.FRAME_S, 2)],
        win_az_span=round(float(span), 1),
        source_id=f"{s['clip']}_s{s['source']}", room=s["clip"].split("_")[1],
    )


def real_floor(w):
    """Score the real recorded FOA over the window against mocap GT."""
    p = FOA / w["split"] / f"{w['clip']}.wav"
    if not p.exists():
        return None
    info = sf.info(str(p)); sr = info.samplerate
    t0, t1 = w["win_t"]
    x, _ = sf.read(str(p), start=int(t0 * sr), stop=int(t1 * sr), always_2d=True)
    if x.shape[0] < sr // 2:
        return None
    tmp = HERE / "_tmp_real.wav"
    sf.write(str(tmp), x[:, :4], sr)
    f0, f1 = w["win_f"]
    gaz, gel = SC.load_gt_window(w["clip"], w["split"], f0, f1)
    r = SC.score_foa(str(tmp), gaz, gel, 0.0, label="real FOA", raw_frame=False)
    # silence structure, same band/window as the scorer
    az, el, e, t = SC.doa_with_energy(x[:, :4].T.astype(np.float64), sr)
    es = np.sort(e)[::-1]
    r["w_top10"] = round(float(es[:max(1, len(es) // 10)].sum() / (e.sum() + 1e-20)), 3)
    r["frac_lo"] = round(float((e < 0.01 * e.max()).mean()), 3)
    r.pop("foa", None)
    return r


def main():
    segs = [s for s in INV
            if (s["split"], s["clip"]) in have and s["dur_s"] >= MIN_DUR
            and s["az_span"] >= MOVE_SPAN]
    wins, seen = [], set()
    for s in sorted(segs, key=lambda s: (s["clip"], s["f_start"])):
        w = build(s)
        if w["tag"] in seen:
            continue
        seen.add(w["tag"]); wins.append(w)
    print(f"windows {len(wins)} | sources {len({w['source_id'] for w in wins})} | "
          f"rooms {len({w['room'] for w in wins})} | CONT {sum(w['cont'] for w in wins)}")

    for w in wins:
        w["real"] = real_floor(w)
        st = "CONT" if w["cont"] else "INT "
        rr = w["real"]
        print(f"{st} {w['tag']:34s} {'/'.join(w['class_names']):22s} span {w['win_az_span']:5.1f} "
              + (f"floor {rr['azmae_ew']:6.2f} hi {rr['azmae_hi']:6.2f} r {rr['r']:+.2f} "
                 f"top10w {rr['w_top10']:.2f} lo {rr['frac_lo']:.2f}" if rr else "NO REAL FOA"))

    out = HERE / "selected_movers_allclass.json"
    json.dump(dict(n=len(wins), windows=wins), open(out, "w"), indent=1)
    (HERE / "new_tags_movers.txt").write_text("\n".join(w["tag"] for w in wins) + "\n")

    def agg(sel):
        v = [w["real"]["azmae_ew"] for w in wins if sel(w) and w["real"]]
        h = [w["real"]["azmae_hi"] for w in wins if sel(w) and w["real"]]
        return len(v), (np.median(v) if v else float("nan")), (np.median(h) if h else float("nan"))
    print("\n--- real-FOA decoder floor (median AzMAE, deg) ---")
    for name, sel in (("CONT (paper's classes)", lambda w: w["cont"]),
                      ("INTERMITTENT (new)", lambda w: not w["cont"]),
                      ("ALL", lambda w: True)):
        n, m, mh = agg(sel)
        print(f"{name:26s} n={n:3d}  ew {m:6.2f}  hi {mh:6.2f}")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
