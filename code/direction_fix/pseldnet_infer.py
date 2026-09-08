"""C3-full: standalone PSELDnet (multi-ACCDOA HTS-AT) inference wrapper.

Loads the published DataSynthSELD-pretrained checkpoint `mACCDOA-HTSAT-0.567.ckpt`
WITHOUT hydra / lightning / h5, runs the repo's LogmelIV FOA front-end, and decodes
the (multi-)ACCDOA output to a dominant-source azimuth(t) / elevation(t) track @ 10 Hz.

Channel order: the repo's LogmelIV extractor reads on-disk ch [0,1,2,3] as (W, ch1, ch2, ch3)
and was TRAINED on STARSS23 FOA fed directly (AmbiX ACN [W,Y,Z,X]).  Every FOA wav we score
in V1b/V1c is already stored in that same ACN [W,Y,Z,X] order (scoring.doa_with_energy unpacks
`W,Y,Z,X = foa`), so we feed those wavs DIRECTLY -- identical to how PSELDnet saw STARSS23 in
training.  The model's output azimuth then lives in the DCASE/STARSS23 DoA convention; one global
(sign, offset) constant maps it to the mocap frame (calibrated on real STARSS23, mirrors V1b DSP).

Decode: multi-ACCDOA flat vector [t0x,t0y,t0z, t1x,t1y,t1z, t2x,t2y,t2z] each of length nb_classes
-> reshape (T, 3 tracks, 3 xyz, C).  Per frame take the (track,class) with the largest vector
magnitude (dominant active source) -> unit vector -> az=atan2(y,x), el=atan2(z,hypot(x,y)); the
magnitude is the per-frame activity weight (analogue of the DSP intensity energy).
"""
from __future__ import annotations
import sys, os
import numpy as np
import torch

REPO = "<ROOT>/mmhoa/icassp2027/spike_week12/C3_recon/PSELDNets"
CKPT = os.path.join(REPO, "ckpts", "mACCDOA-HTSAT-0.567.ckpt")
sys.path.insert(0, os.path.join(REPO, "src"))

from omegaconf import OmegaConf                       # noqa: E402
from utils.feature import LogmelIV_Extractor          # noqa: E402
import models.multi_accdoa as multi_accdoa            # noqa: E402

SR = 24000
CLIP_S = 10.0                # HTS-AT native clip length (model asserts 5 or 10 s)
FRAME_HZ = 10.0              # 0.1 s label resolution
_CFG = OmegaConf.create({
    "data": {"sample_rate": SR, "nfft": 1024, "n_mels": 64, "hoplen": 240, "window": "hann"},
    "adapt": {"method": ""},
    "model": {"decoder": None, "num_decoder_layers": 2},
})
# HTS-AT structural kwargs (configs/model/htsat.yaml), minus audioset load (we load full ckpt)
_KW = dict(spec_size=256, patch_size=4, patch_stride=(4, 4), embed_dim=96,
           depths=(2, 2, 6, 2), num_heads=(4, 8, 16, 32), window_size=8, mlp_ratio=4,
           qkv_bias=True, drop_rate=0.0, attn_drop_rate=0.0, drop_path_rate=0.1,
           ape=False, patch_norm=True, norm_before_mlp="ln",
           audioset_pretrain=False, pretrained_path=None)


class PSELDnet:
    def __init__(self, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        sd = torch.load(CKPT, map_location="cpu", weights_only=False)["state_dict"]
        # strip lightning / torch.compile prefixes; drop bundled af_extractor (we rebuild it)
        net = {}
        for k, v in sd.items():
            if k.startswith("af_extractor."):
                continue
            k2 = k.replace("net._orig_mod.", "").replace("net.", "")
            net[k2] = v
        # infer nb_classes from the multi-ACCDOA head: out = nb_classes * 3 tracks * 3 xyz
        head = net["tscam_conv.weight"]
        self.nb_classes = head.shape[0] // 9
        assert head.shape[0] % 9 == 0, head.shape
        self.model = multi_accdoa.HTSAT(_CFG, self.nb_classes, in_channels=7, **_KW)
        missing, unexpected = self.model.load_state_dict(net, strict=False)
        # only tolerate genuinely-absent optional buffers; fail loudly otherwise
        missing = [m for m in missing if "num_batches_tracked" not in m]
        if missing or unexpected:
            print(f"[PSELDnet] load_state_dict missing={missing[:6]}(+{max(0,len(missing)-6)}) "
                  f"unexpected={unexpected[:6]}(+{max(0,len(unexpected)-6)})", file=sys.stderr)
        assert not unexpected, f"unexpected ckpt keys: {unexpected[:8]}"
        self.model.eval().to(self.device)
        self.ext = LogmelIV_Extractor(_CFG).eval().to(self.device)

    @torch.no_grad()
    def doa_track(self, foa_4xN: np.ndarray, sr: int):
        """foa_4xN: (4, N) ACN [W,Y,Z,X].  Returns az_deg, el_deg, weight, t_sec @10 Hz.

        Pads/trims to exactly 10 s so the HTS-AT gets its native clip; returns all 100 frames.
        Caller trims to the scored sub-window.
        """
        x = torch.as_tensor(np.ascontiguousarray(foa_4xN), dtype=torch.float32)
        if sr != SR:
            import torchaudio
            x = torchaudio.functional.resample(x, sr, SR)
        n_tgt = int(round(CLIP_S * SR))
        if x.shape[1] >= n_tgt:
            x = x[:, :n_tgt]
        else:
            x = torch.nn.functional.pad(x, (0, n_tgt - x.shape[1]))
        x = x.unsqueeze(0).to(self.device)                     # (1,4,240000)
        feat = self.ext(x)                                     # (1,7,T,64)
        out = self.model(feat)["multi_accdoa"][0].cpu().numpy()  # (Tf, 9*C)
        Tf, C = out.shape[0], self.nb_classes
        acc = out.reshape(Tf, 3, 3, C)                         # (T, track, xyz, class)
        mag = np.sqrt((acc ** 2).sum(axis=2))                  # (T, track, class)
        # dominant (track,class) per frame
        flat = mag.reshape(Tf, -1)
        idx = flat.argmax(axis=1)
        tr, cl = np.unravel_index(idx, (3, C))
        fr = np.arange(Tf)
        vec = acc[fr, tr, :, cl]                               # (T,3) = (x,y,z)
        weight = mag[fr, tr, cl]                               # (T,)
        vx, vy, vz = vec[:, 0], vec[:, 1], vec[:, 2]
        az = np.degrees(np.arctan2(vy, vx))
        el = np.degrees(np.arctan2(vz, np.hypot(vx, vy)))
        t = np.arange(Tf) / FRAME_HZ + 0.5 / FRAME_HZ          # frame-center times
        return az, el, weight, t


if __name__ == "__main__":
    import soundfile as sf
    net = PSELDnet()
    print("nb_classes", net.nb_classes, "device", net.device)
    wav = "<ROOT>/mmhoa/data/starss23/foa_dev/dev-test-tau/fold4_room15_mix001.wav"
    a, sr = sf.read(wav, always_2d=True)
    seg = a[int(1.7 * sr):int(11.7 * sr)].T                    # 10 s from t0=1.7 (static window)
    az, el, w, t = net.doa_track(seg, sr)
    print("track frames", len(az), "az[:5]", np.round(az[:5], 1),
          "el[:5]", np.round(el[:5], 1), "w range", round(float(w.min()), 3), round(float(w.max()), 3))
