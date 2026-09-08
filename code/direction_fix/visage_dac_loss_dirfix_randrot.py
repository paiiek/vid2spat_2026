"""C1-scaled - ViSAGe real objective (per-channel DAC-RVQ codec) on the FULL population.

Identical per-pair math to visage_dac_loss.py: (A) per-channel peak-normalised recon
fidelity, (B) token-target movement at matched whole-FOA level. The ONLY changes:
  * SEGS auto-discovered = every segment with both raw and oracle FOA present.
  * per-segment paired statistics added, so ViSAGe gets its OWN oracle-lower fraction
    instead of borrowing OmniAudio's 7/12 (they are different objectives).
  * the synthetic azimuth sweep is not re-run: it does not depend on n and is unchanged
    in results/visage_dac_loss.json.
Results go to results/visage_dac_loss_dirfix_randrot.json; the n=12 file is left intact.
"""
from __future__ import annotations
import os, sys, json, glob, time
import numpy as np
import torch
import soundfile as sf
import librosa

sys.path.insert(0, "<ROOT>/mmhoa/vid2spatial_v2")
import dac  # noqa: E402

ROOT = "<ROOT>/mmhoa/icassp2027/spike_week12"
V1B = "<ROOT>/mmhoa/icassp2027/spike_week12/V1b_phase2_dirfix_rand"
OUT = "<ROOT>/mmhoa-vid2spatial/mmhoa/icassp2027/spike_week12/C1_real_losses/results"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DAC_SR = 44100

SEGS_12 = [
    "fold3_room12_mix003_574", "fold4_room24_mix012_445", "fold4_room15_mix004_1205",
    "fold4_room24_mix012_725", "fold3_room21_mix020_480", "fold4_room15_mix010_1306",
    "fold4_room23_mix011_452", "fold3_room22_mix008_383", "fold4_room15_mix001_17",
    "fold4_room15_mix003_1872", "fold4_room23_mix010_73", "fold3_room22_mix007_738",
]


def discover_segs():
    raw = {os.path.basename(p).split(".visage_sam2")[0]
           for p in glob.glob(f"{V1B}/foa/*.visage_sam2.foa.wav")}
    orc = {os.path.basename(p).split(".resteer_oracle")[0]
           for p in glob.glob(f"{V1B}/foa/*.resteer_oracle.wav")}
    return sorted(raw & orc)


def load_foa_raw(path):
    x, sr = sf.read(path)
    x = x.T.astype(np.float32)
    if sr != DAC_SR:
        x = np.stack([librosa.resample(c, orig_sr=sr, target_sr=DAC_SR) for c in x])
    return x


def peaknorm_ch(ch, target=0.5):
    return ch * (target / (float(np.max(np.abs(ch))) + 1e-9))


def wnorm_foa(x, target_wrms=0.03):
    return x * (target_wrms / (float(np.sqrt(np.mean(x[0] ** 2))) + 1e-9))


def multiscale_logmel_l1(a, b, sr=DAC_SR):
    tot = 0.0
    for n_fft in (512, 1024, 2048):
        hop = n_fft // 4
        ma = librosa.feature.melspectrogram(y=a, sr=sr, n_fft=n_fft, hop_length=hop, n_mels=80, power=1.0)
        mb = librosa.feature.melspectrogram(y=b, sr=sr, n_fft=n_fft, hop_length=hop, n_mels=80, power=1.0)
        tot += np.mean(np.abs(np.log(np.maximum(ma, 1e-5)) - np.log(np.maximum(mb, 1e-5))))
    return tot / 3.0


@torch.no_grad()
def dac_channel(dac_model, ch):
    x = torch.from_numpy(ch).float()[None, None].to(DEVICE)
    x = dac_model.preprocess(x, DAC_SR)
    out = dac_model.encode(x)
    z, codes = out[0], out[1]
    y = dac_model.decode(z).squeeze().float().cpu().numpy()
    return y, codes.squeeze(0).cpu().numpy()


def analyze_pair(dac_model, raw, orc):
    melA_raw, melA_orc, wavA_raw, wavA_orc = [], [], [], []
    for c in range(4):
        for foa, mel, wav in ((raw, melA_raw, wavA_raw), (orc, melA_orc, wavA_orc)):
            ch = peaknorm_ch(foa[c])
            recon, _ = dac_channel(dac_model, ch)
            n = min(len(ch), len(recon))
            mel.append(multiscale_logmel_l1(ch[:n], recon[:n]))
            wav.append(float(np.mean(np.abs(ch[:n] - recon[:n]))))
    rw, ow = wnorm_foa(raw), wnorm_foa(orc)
    disc = []
    for c in range(4):
        _, cr = dac_channel(dac_model, rw[c])
        _, co = dac_channel(dac_model, ow[c])
        t = min(cr.shape[1], co.shape[1])
        disc.append(float(np.mean(cr[:, :t] != co[:, :t])))
    return dict(recon_mel_raw=float(np.mean(melA_raw)), recon_mel_oracle=float(np.mean(melA_orc)),
                recon_wav_raw=float(np.mean(wavA_raw)), recon_wav_oracle=float(np.mean(wavA_orc)),
                token_disagree_WYZX=disc)


def paired_stats(pcts, deltas):
    from scipy import stats
    p = np.asarray(pcts, float); d = np.asarray(deltas, float)
    n = len(p); n_lower = int((d < 0).sum())
    se = p.std(ddof=1) / np.sqrt(n)
    t, tp = stats.ttest_1samp(p, 0.0)
    return dict(n=n, n_oracle_lower=n_lower, frac_oracle_lower=n_lower / n,
                sign_test_p=float(stats.binomtest(n_lower, n, 0.5).pvalue),
                wilcoxon_p=float(stats.wilcoxon(d).pvalue) if n >= 6 else float("nan"),
                pct_mean=float(p.mean()), pct_median=float(np.median(p)),
                pct_sd=float(p.std(ddof=1)), pct_abs_median=float(np.median(np.abs(p))),
                pct_ci95=[float(p.mean() - 1.96 * se), float(p.mean() + 1.96 * se)],
                ttest_t=float(t), ttest_p=float(tp),
                mde_80pct=float(2.8 * p.std(ddof=1) / np.sqrt(n)))


def main():
    segs = discover_segs()
    print(f"> discovered {len(segs)} complete pairs (n=12 run used 12)", flush=True)
    print(f"> loading DAC 44khz on {DEVICE}", flush=True)
    dac_model = dac.DAC.load(dac.utils.download(model_type="44khz")).to(DEVICE).eval()

    rows, t0 = [], time.time()
    for i, tag in enumerate(segs, 1):
        r = analyze_pair(dac_model,
                         load_foa_raw(f"{V1B}/foa/{tag}.visage_sam2.foa.wav"),
                         load_foa_raw(f"{V1B}/foa/{tag}.resteer_oracle.wav"))
        r["tag"] = tag
        r["in_orig_12"] = tag in SEGS_12
        r["mel_delta"] = r["recon_mel_oracle"] - r["recon_mel_raw"]
        r["mel_pct"] = 100 * r["mel_delta"] / (r["recon_mel_raw"] + 1e-12)
        rows.append(r)
        el = time.time() - t0
        print(f"  [{i}/{len(segs)}] {tag}: mel raw={r['recon_mel_raw']:.4f} "
              f"orc={r['recon_mel_oracle']:.4f} ({r['mel_pct']:+.1f}%) "
              f"tokΔ YZX={['%.0f'%(v*100) for v in r['token_disagree_WYZX'][1:]]}  "
              f"[{el/60:.1f}m, eta {el/i*(len(segs)-i)/60:.0f}m]", flush=True)
        if i % 20 == 0:
            json.dump(dict(model="visage", partial=True, per_seg=rows),
                      open(f"{OUT}/visage_dac_loss_dirfix_randrot.partial.json", "w"), indent=2)

    def agg(rk, ok):
        a = float(np.mean([x[rk] for x in rows])); b = float(np.mean([x[ok] for x in rows]))
        return dict(raw=a, oracle=b, delta=b - a, pct=100 * (b - a) / (abs(a) + 1e-12))

    disc = np.array([x["token_disagree_WYZX"] for x in rows])
    summary = dict(n=len(rows),
                   recon_mel=agg("recon_mel_raw", "recon_mel_oracle"),
                   recon_wav=agg("recon_wav_raw", "recon_wav_oracle"),
                   token_disagree_WYZX_mean=[float(v) for v in disc.mean(0)],
                   token_disagree_WYZX_sd=[float(v) for v in disc.std(0, ddof=1)],
                   recon_mel_paired=paired_stats([x["mel_pct"] for x in rows],
                                                 [x["mel_delta"] for x in rows]))
    sub = [x for x in rows if x["in_orig_12"]]
    if len(sub) >= 6:
        summary["subset_orig12_recon_mel_paired"] = paired_stats(
            [x["mel_pct"] for x in sub], [x["mel_delta"] for x in sub])

    json.dump(dict(model="visage",
                   real_objective="per-channel DAC-RVQ token CE (codec-defined); "
                                  "energy_map=input saliency, not loss",
                   note="synth_sweep unchanged, see visage_dac_loss.json",
                   per_seg=rows, summary=summary),
              open(f"{OUT}/visage_dac_loss_dirfix_randrot.json", "w"), indent=2)

    s = summary["recon_mel_paired"]
    print("\n=== ViSAGe DAC real objective, SCALED (raw vs oracle) ===")
    print(f"  n={s['n']}  recon-mel oracle-LOWER in {s['n_oracle_lower']}/{s['n']} "
          f"({s['frac_oracle_lower']*100:.0f}%)  sign-test p={s['sign_test_p']:.3f}")
    print(f"  pct mean {s['pct_mean']:+.1f}%  median {s['pct_median']:+.1f}%  "
          f"95% CI [{s['pct_ci95'][0]:+.1f}, {s['pct_ci95'][1]:+.1f}]%  MDE={s['mde_80pct']:.1f}%")
    print(f"  token-target movement WYZX mean: "
          f"{['%.1f%%'%(v*100) for v in summary['token_disagree_WYZX_mean']]}")
    print(f"wrote {OUT}/visage_dac_loss_dirfix_randrot.json")


if __name__ == "__main__":
    main()
