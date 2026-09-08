"""Binaural renders for LISTENING ONLY -- not evidence, and not a listening test.

WHY THIS EXISTS
    The paper deliberately reports angular error and makes no perceptual claim: "we do not claim the
    corrected 14--17 deg residual is perceptually indistinguishable from correct placement." A
    listening test needs participants and is out of scope before the deadline.

    What is *not* out of scope is letting the author hear what the numbers describe, on the same
    clips the paper quotes, before committing to how the residual is characterised. These renders
    are a sanity aid for the author's own ears. **No number in the paper may cite this directory.**

METHOD (deliberately simple and stated, because it is not evidence)
    FOA (AmbiX, ACN/SN3D) -> 12 virtual loudspeakers on the horizontal circle by a basic first-order
    decode p_k = 0.5*W + (X*cos(az_k) + Y*sin(az_k)) -> convolved with the nearest-azimuth HRIR from
    a KEMAR SOFA set (horizontal plane, 1 deg spacing) -> summed. Elevation is discarded, which
    costs nothing here: this corpus's elevation range is ~0.5 deg.

WHAT IS RENDERED, per clip
    real     : the actual STARSS23 FOA recording (the ground truth field)
    raw      : the generator's output
    predicted: our re-steer along the vision-predicted trajectory
    oracle   : our re-steer along the mocap trajectory
"""
from __future__ import annotations
import os, sys, json
import numpy as np
import soundfile as sf
import h5py
from scipy.signal import fftconvolve, resample_poly

HERE = os.path.dirname(os.path.abspath(__file__))
# generator/re-steer outputs live in the ORIGINAL worktree; this one holds only tracked files
FOA = "<ROOT>/mmhoa/icassp2027/spike_week12/V1b_phase2/foa"
REAL = "<ROOT>/mmhoa/data/starss23/foa_dev"
SOFA = "<ROOT>/mmhoa/dreamscape_references/immersive-audio-engine/Resources/KEMAR_HRTFs_lfcorr.sofa"
OUT = os.path.join(HERE, "renders")
NSPK = 12

CLIPS = ["fold4_room24_mix012_445", "fold3_room21_mix020_480", "fold4_room23_mix011_452"]


def load_hrirs():
    with h5py.File(SOFA, "r") as f:
        ir = np.array(f["Data.IR"])                     # (M, 2, N)
        pos = np.array(f["SourcePosition"])             # (M, 3) az, el, r  (degrees)
        sr = float(np.array(f["Data.SamplingRate"]).ravel()[0])
    horiz = np.abs(pos[:, 1]) < 1e-6
    return ir[horiz], pos[horiz, 0], sr


def binauralise(foa, sr, ir, ir_az, ir_sr):
    """foa: (n, 4) ACN/SN3D [W, Y, Z, X]."""
    if int(ir_sr) != int(sr):                            # bring HRIRs to the signal's rate
        g = np.gcd(int(ir_sr), int(sr))
        ir = resample_poly(ir, int(sr) // g, int(ir_sr) // g, axis=-1)
    W, Y, X = foa[:, 0], foa[:, 1], foa[:, 3]
    out = np.zeros((len(foa) + ir.shape[-1] - 1, 2))
    for k in range(NSPK):
        az = 360.0 * k / NSPK
        p = 0.5 * W + (X * np.cos(np.radians(az)) + Y * np.sin(np.radians(az)))
        j = int(np.argmin(np.abs((ir_az - az + 180) % 360 - 180)))
        for ear in (0, 1):
            out[:, ear] += fftconvolve(p, ir[j, ear])
    return out / (np.max(np.abs(out)) + 1e-9) * 0.89


def main():
    os.makedirs(OUT, exist_ok=True)
    ir, ir_az, ir_sr = load_hrirs()
    manifest = []
    for tag in CLIPS:
        meta_p = os.path.join(FOA, f"{tag}.visage_mocap.foa.meta.json")
        if not os.path.exists(meta_p):
            print(f"  {tag}: no meta, skipped"); continue
        meta = json.load(open(meta_p))
        srcs = {"raw": os.path.join(FOA, f"{tag}.visage_mocap.foa.wav"),
                "predicted": os.path.join(FOA, f"{tag}.resteer_pred.wav"),
                "oracle": os.path.join(FOA, f"{tag}.resteer_oracle.wav")}
        clip = tag.rsplit("_", 1)[0]
        f0 = int(tag.rsplit("_", 1)[1])
        split = "dev-train-sony" if clip.startswith("fold3") else "dev-test-sony"
        for cand in sorted(os.listdir(REAL)):
            p = os.path.join(REAL, cand, clip + ".wav")
            if os.path.exists(p):
                split = cand
                break
        real_p = os.path.join(REAL, split, clip + ".wav")
        if os.path.exists(real_p):
            info = sf.info(real_p)
            t0 = f0 * 0.1                                # frame index is on the 100 ms label grid
            a, sr_r = sf.read(real_p, start=int(t0 * info.samplerate),
                              stop=int((t0 + 5.0) * info.samplerate), always_2d=True)
            sf.write(os.path.join(OUT, f"{tag}.real.bin.wav"),
                     binauralise(a, sr_r, ir, ir_az, ir_sr), int(sr_r))
        for name, p in srcs.items():
            if not os.path.exists(p):
                print(f"  {tag}/{name}: missing"); continue
            a, sr_a = sf.read(p, always_2d=True)
            sf.write(os.path.join(OUT, f"{tag}.{name}.bin.wav"),
                     binauralise(a, sr_a, ir, ir_az, ir_sr), int(sr_a))
        manifest.append(dict(tag=tag, sr=meta["sr"], clip=clip, start_s=f0 * 0.1))
        print(f"  {tag}: rendered")
    json.dump(dict(note="listening aid only; no paper number may cite this", nspk=NSPK,
                   hrtf=os.path.basename(SOFA), clips=manifest),
              open(os.path.join(OUT, "manifest.json"), "w"), indent=1)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
