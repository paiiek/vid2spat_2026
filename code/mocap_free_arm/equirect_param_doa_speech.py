"""E4-SPEECH — the SAME equirect parameter method, run on SPEECH movers.

This is a strict re-run of `equirect_param_doa.py` with exactly one thing changed: the
segment class filter (continuous-dominant {domestic, music, instrument} -> {Fspeech, Mspeech}).
Everything else is held identical:
  * same detector (IDEA-Research/grounding-dino-tiny, fp32, thr=0.20, highest-score box)
  * same frame extraction (ffmpeg, FPS=5.0, full equirect frame, same window length 5 s)
  * same longitude mapping az = sign*(0.5 - cx_norm)*360
  * same sign = +1, TAKEN FROM the original run (NOT recalibrated on speech)
  * same scoring: per-segment median |circ(az_eq - mocap_az)| at detection times
  * same segment-selection criteria as V1b_phase2/pick_windows.py:
        single-source inventory, class set subset of the target classes,
        az_span >= 30 deg, dur_s >= 5 s, best 5 s sub-window by max excursion (cap 60 deg)
    with NO per-clip cap and NO top-N cap (the original 13 likewise exceeded the cap).
Writes equirect_param_speech.json in the same schema as equirect_param.json.
"""
from __future__ import annotations
import os, sys, json, glob
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
V1B = os.path.join(HERE, "..", "V1b_phase2")
sys.path.insert(0, V1B)
sys.path.insert(0, os.path.join(HERE, "..", "E2_detector_seeded"))
from scoring import load_gt_window          # noqa
from pick_windows import seg_az, best_window, has_video, CLS  # noqa
import run_det_seeded as DET                # noqa
from equirect_param_doa import circ, equirect_frames, az_from_equirect_cx, FPS  # noqa

INV = "<ROOT>/mmhoa/icassp2027/spike_week12/V1b_starss23/results/single_source_inventory.json"
SPEECH = {0: "Fspeech", 1: "Mspeech"}
# Prompt convention, following the existing CLASS_PROMPT pattern (visual instantiations of the
# sound class, ending in the generic person fallback). Declared BEFORE seeing any result.
PRIMARY_PROMPT = "a person talking. a person speaking. a person."
GENDERED_PROMPT = {"Fspeech": "a woman talking. a woman. a person.",
                   "Mspeech": "a man talking. a man. a person."}
SIGN = 1.0  # from equirect_param.json (the original joint calibration). NOT re-fit here.


def select_speech_segments():
    inv = json.load(open(INV))
    out = []
    for s in inv["segments"]:
        cs = set(s["classes"])
        if not cs or not cs <= set(SPEECH):
            continue
        if s["az_span"] < 30 or s["dur_s"] < 5:
            continue
        if not has_video(s["clip"], s["split"]):
            continue
        az, _ = seg_az(s["clip"], s["split"], s["f_start"], s["f_end"])
        wf0, wf1, span = best_window(az, s["f_start"])
        out.append(dict(tag=f"{s['clip']}_{wf0}", clip=s["clip"], split=s["split"],
                        class_names=[CLS[c] for c in s["classes"]],
                        win_f=[int(wf0), int(wf1)],
                        win_t=[round(wf0 * 0.1, 2), round((wf1 + 1) * 0.1, 2)],
                        win_az_span=round(float(span), 1), dur_s=s["dur_s"]))
    out.sort(key=lambda d: -d["dur_s"])
    return out


def run(segs, prompt_of, label):
    per = []
    for s in segs:
        tag = s["tag"] + "_" + label
        cls = s["class_names"][0]
        prompt = prompt_of(cls)
        f0, f1 = s["win_f"]; t0, t1 = s["win_t"]
        gt_az, _ = load_gt_window(s["clip"], s["split"], f0, f1)
        try:
            fdir, _ = equirect_frames(s["clip"], s["split"], t0, t1, tag)
        except Exception as ex:
            print(f"  {tag}: ffmpeg fail {repr(ex)[:80]}"); continue
        frames = sorted(glob.glob(os.path.join(fdir, "*.jpg")))
        cxs, tts = [], []
        for i, fp in enumerate(frames):
            dets, size = DET.detect(fp, prompt, thr=0.20)
            if not dets:
                continue
            d = max(dets, key=lambda d: d["score"])
            cxs.append(0.5 * (d["box"][0] + d["box"][2]) / size[0]); tts.append(i / FPS)
        if len(cxs) < 5:
            print(f"  {s['tag']} [{cls}]: too few detections ({len(cxs)})"); continue
        cxs = np.array(cxs); tts = np.array(tts)
        gi = np.clip(np.round(tts / 0.1).astype(int), 0, len(gt_az) - 1)
        per.append(dict(tag=s["tag"], clip=s["clip"], cls=cls, cx=cxs,
                        gaz=np.asarray(gt_az)[gi], n=len(cxs)))
        print(f"  {s['tag']} [{cls}]: {len(cxs)} detections")
    rows = []
    for p in per:
        az_eq = az_from_equirect_cx(p["cx"], SIGN)
        rows.append(dict(tag=p["tag"], clip=p["clip"], cls=p["cls"], n=p["n"],
                         azmae_geo=round(float(np.median(np.abs(circ(az_eq, p["gaz"]))))
                                         , 1),
                         gt_span=round(float(np.ptp(np.degrees(np.unwrap(np.radians(p["gaz"]))))), 1)))
    return rows


def stats(rows, key="azmae_geo"):
    v = np.array([r[key] for r in rows], float)
    byclip = {}
    for r in rows:
        byclip.setdefault(r["clip"], []).append(r[key])
    cm = np.array([np.mean(x) for x in byclip.values()])
    return dict(n=len(v), median=round(float(np.median(v)), 1), mean=round(float(v.mean()), 1),
                n_clips=len(cm), clip_median=round(float(np.median(cm)), 1),
                clip_mean=round(float(cm.mean()), 1))


def main():
    segs = select_speech_segments()
    print(f"selected {len(segs)} speech movers "
          f"({sum(s['class_names'][0]=='Fspeech' for s in segs)} F / "
          f"{sum(s['class_names'][0]=='Mspeech' for s in segs)} M) "
          f"from {len({s['clip'] for s in segs})} clips")
    for s in segs:
        print("   ", s["tag"], s["class_names"], "dur", s["dur_s"], "win_span", s["win_az_span"])

    print("\n--- PRIMARY prompt:", PRIMARY_PROMPT)
    rows = run(segs, lambda c: PRIMARY_PROMPT, "sp")
    print("\n--- SENSITIVITY gendered prompt")
    rows_g = run(segs, lambda c: GENDERED_PROMPT[c], "spg")

    def blocks(rr):
        o = dict(pooled=stats(rr))
        for c in ("Fspeech", "Mspeech"):
            sub = [r for r in rr if r["cls"] == c]
            if sub:
                o[c] = stats(sub)
        return o

    out = dict(sign=SIGN, prompt=PRIMARY_PROMPT, rows=rows,
               stats=blocks(rows),
               sensitivity_gendered_prompt=dict(prompt=GENDERED_PROMPT, rows=rows_g,
                                                stats=blocks(rows_g)))
    # recompute the ORIGINAL 13 on the same footing (incl. clip clustering)
    orig = json.load(open(os.path.join(HERE, "equirect_param.json")))["rows"]
    for r in orig:
        r["clip"] = r["tag"].rsplit("_", 1)[0]
    out["original_nonspeech_13"] = stats(orig)
    json.dump(out, open(os.path.join(HERE, "equirect_param_speech.json"), "w"), indent=2,
              default=float)
    print("\n=== E4-SPEECH ===")
    for k, v in out["stats"].items():
        print(f"  {k:10s} {v}")
    print(f"  gendered-pooled {out['sensitivity_gendered_prompt']['stats']['pooled']}")
    print(f"  ORIGINAL 13 (non-speech) {out['original_nonspeech_13']}")
    print("wrote equirect_param_speech.json")


if __name__ == "__main__":
    main()
