"""audio_detector training: MobileNetV3-Small (ImageNet init, frozen BN) on GPU with waveform-level mixing
of public data, spectrograms rendered on GPU with the exact dataset recipe.

Modes
  --cv      : repeated stratified K-fold over the 56 labelled clips (train+valid). Reports out-of-fold
              metrics along the training curve so the step count and wake threshold are chosen on 56 clips,
              not on the 8 valid clips.
  --final   : train N seeds on all 56 labelled clips (+ external) for --steps, save checkpoints.

python train.py --cv --tag ext            # with external data
python train.py --cv --tag noext --no-external
python train.py --final --steps 1500 --seeds 3 --tag final
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from sklearn.metrics import f1_score
from sklearn.model_selection import RepeatedStratifiedKFold

from common import (CLASSES, CLS2IDX, DATA, EVAL_HOP_SEC, M1, ROOT, SR, TorchSpectrogram, aggregate_windows, fit_length,
                    load_split, read_audio)

DEV = "cuda" if torch.cuda.is_available() else "cpu"
PRETRAINED = ROOT / "models" / "mobilenetv3" / "mobilenet_v3_small-047dcff4.pth"
BACKBONES = {  # name -> (torchvision constructor, ImageNet weights file, feature channels)
    "small": ("mobilenet_v3_small", PRETRAINED, 576),
    "large": ("mobilenet_v3_large", ROOT / "models" / "mobilenetv3" / "mobilenet_v3_large-8738ca79.pth", 960),
    "mn10as": ("efficientat_mn10_as", None, 1280),    # AudioSet-pretrained, raw-waveform input (audio_mn.py)
    "cnn14": ("panns_cnn14_16k", None, 2048),         # AudioSet-pretrained PANNs, raw-waveform input (audio_panns.py)
}
IGNORE = -100


# ----------------------------------------------------------------------------- model
class Net(nn.Module):
    def __init__(self, dropout=0.3, backbone="small", pretrained=True):
        super().__init__()
        ctor, wfile, ch = BACKBONES[backbone]
        self.wave_input = backbone in ("mn10as", "cnn14")
        if backbone == "cnn14":
            from audio_panns import PannsLogMel, cnn14_backbone
            self.frontend = PannsLogMel()
            self.features, ch = cnn14_backbone(pretrained)
            self.pre_neck = nn.Identity()
        elif self.wave_input:
            from audio_mn import LogMelFrontend, mn10_backbone
            self.frontend = LogMelFrontend()
            self.features, self.pre_neck, ch = mn10_backbone(pretrained)
        else:
            m = getattr(torchvision.models, ctor)(weights=None)
            if pretrained:
                m.load_state_dict(torch.load(wfile, map_location="cpu"))
            self.features = m.features
            self.pre_neck = None
        self.neck = nn.Sequential(nn.Linear(ch, 256), nn.Hardswish(), nn.Dropout(dropout))
        self.cls_head = nn.Linear(256, 4)
        self.wake_head = nn.Linear(256, 1)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        for mod in self.features.modules():
            if isinstance(mod, nn.BatchNorm2d):
                for p in mod.parameters():
                    p.requires_grad_(False)

    def train(self, mode=True):
        super().train(mode)
        for mod in self.features.modules():
            if isinstance(mod, nn.BatchNorm2d):
                mod.eval()                                    # frozen BN statistics
        return self

    def forward(self, x, aug=False):
        """x: [B,3,224,224] image (ImageNet backbones) or [B,N] 16 kHz waveform (mn10as)."""
        if self.wave_input:
            S = self.frontend(x)
            if aug:
                S = spec_augment(S)
            h = self.pre_neck(self.features(S))
        else:
            h = F.adaptive_avg_pool2d(self.features((x - self.mean) / self.std), 1).flatten(1)
        h = self.neck(h)
        return self.cls_head(h), self.wake_head(h).squeeze(1)


# ----------------------------------------------------------------------------- data
class Pool:
    """int16 [N, 80000] pool. Small pools live on the GPU. Big ones (memory-mapped, too big for RAM/6 GB GPU) keep a
    random `cache` subset on the GPU, re-drawn from disk every `refresh` uses, so training still sees the whole pool.
    pool[idx] -> int16 tensor on DEV; len(pool) = size of the current subset."""
    cache, refresh = 3000, 250              # re-draw the GPU subset every `refresh` training steps

    def __init__(self, arr, labels=None):
        self.a, self.labels_all = arr, labels
        self.uses = 0; self.big = len(arr) > self.cache
        self.y = None
        self._draw()

    def _draw(self):
        if not self.big:
            self.x = torch.from_numpy(np.ascontiguousarray(self.a)).to(DEV)
            sel = np.arange(len(self.a))
        else:
            # 12 random contiguous blocks: near-sequential disk reads (scattered rows were ~10x slower)
            nb = 12; bl = self.cache // nb
            starts = np.sort(np.random.choice(len(self.a) - bl, nb, replace=False))
            sel = np.unique(np.concatenate([np.arange(s0, s0 + bl) for s0 in starts]))
            self.x = torch.from_numpy(np.ascontiguousarray(self.a[sel])).to(DEV)
        if self.labels_all is not None:
            self.y = torch.as_tensor(self.labels_all[sel], device=DEV)

    def __len__(self):
        return len(self.x)

    def tick(self):
        """Call once per training step (between batches, so labels and samples stay consistent)."""
        self.uses += 1
        if self.big and self.uses % self.refresh == 0:
            self._draw()

    def __getitem__(self, idx):
        return self.x[idx]


def load_pools(use_external, pool_dir=None):
    P = {}
    pools = pool_dir or DATA / "pools"
    if use_external:
        P["drone"] = Pool(np.load(pools / "drone.npy", mmap_mode="r"))
        P["nodrone"] = Pool(np.load(pools / "nodrone.npy", mmap_mode="r"))
        ext = "ext_all_shuf" if (pools / "ext_all_shuf.npy").exists() else "ext_all"   # shuffled copy: block reads mix classes
        if (pools / f"{ext}.npy").exists():                 # ESC-50 + FSD50K, labelled
            P["esc"] = Pool(np.load(pools / f"{ext}.npy", mmap_mode="r"), labels=np.load(pools / f"{ext}_y.npy"))
        else:
            esc_x, esc_y = [], []
            for c in CLASSES[1:]:
                a = np.load(pools / f"esc_{c}.npy"); esc_x.append(a); esc_y += [CLS2IDX[c]] * len(a)
            P["esc"] = Pool(np.concatenate(esc_x), labels=np.array(esc_y))
    hn = DATA / "pools" / "hardneg.npy"                    # always from the main pool dir          # own recordings of false-wake sounds (fan, hum...), tools/make_hardneg.py
    if hn.exists():
        P["hardneg"] = Pool(np.load(hn))
    return P


def i16(x):
    return x.float() / 32767.0


def rand_gain_db(n, lo, hi):
    return 10 ** (torch.empty(n, device=DEV).uniform_(lo, hi) / 20)


def mix_at_snr(bg, fg, snr_db):
    pb = bg.pow(2).mean(1, keepdim=True) + 1e-8
    pf = fg.pow(2).mean(1, keepdim=True) + 1e-8
    k = torch.sqrt(pb / pf * 10 ** (snr_db.view(-1, 1) / 10))
    return bg + k * fg


def roll_batch(x):
    shifts = torch.randint(0, x.shape[1], (x.shape[0],), device=DEV)
    idx = (torch.arange(x.shape[1], device=DEV)[None, :] + shifts[:, None]) % x.shape[1]
    return torch.gather(x, 1, idx)


_WIN512 = None


def degrade(x, p=1.0):
    """Make clean external audio look like the field clips (compressed online-video audio):
    random low-pass, codec-like spectral holes, broadband hiss, clicks/handling bursts. Applied per-sample with prob p."""
    global _WIN512
    B, N = x.shape
    sel = torch.rand(B, device=DEV) < p
    if not sel.any():
        return x
    if _WIN512 is None:
        _WIN512 = torch.hann_window(512, device=DEV)
    y = x.clone()
    S = torch.stft(y, 512, 128, window=_WIN512, return_complex=True)          # [B,257,T]
    F_, T_ = S.shape[1], S.shape[2]
    fr = torch.arange(F_, device=DEV)[None, :, None]
    # low-pass at 3-8 kHz (p=0.6)
    cut = torch.where(torch.rand(B, device=DEV) < 0.6, torch.randint(96, 257, (B,), device=DEV), torch.full((B,), 257, device=DEV))
    S = S * (fr < cut[:, None, None]).float()
    # codec holes: above a random 2-6 kHz, zero random TF blobs (p=0.5)
    hole_lo = torch.randint(64, 192, (B,), device=DEV)[:, None, None]
    blobs = torch.rand(B, F_ // 8 + 1, T_ // 8 + 1, device=DEV)
    blobs = F.interpolate(blobs[:, None], size=(F_, T_), mode="nearest")[:, 0]
    dens = torch.rand(B, 1, 1, device=DEV) * 0.5 * (torch.rand(B, 1, 1, device=DEV) < 0.5).float()
    S = S * (~((fr >= hole_lo) & (blobs < dens))).float()
    y = torch.istft(S, 512, 128, window=_WIN512, length=N)
    # broadband hiss at 5-35 dB SNR (p=0.5)
    rms = y.pow(2).mean(1, keepdim=True).sqrt() + 1e-6
    snr = torch.empty(B, 1, device=DEV).uniform_(5, 35)
    noise = torch.randn_like(y) * rms / 10 ** (snr / 20)
    y = y + noise * (torch.rand(B, 1, device=DEV) < 0.5).float()
    # clicks / handling bursts (p=0.4): a few 5-30 ms broadband bursts
    burst = torch.zeros_like(y)
    for _ in range(4):
        t0 = torch.randint(0, N - 480, (B,), device=DEV)
        L = torch.randint(80, 480, (B,), device=DEV)
        ar = torch.arange(N, device=DEV)[None]
        m = ((ar >= t0[:, None]) & (ar < (t0 + L)[:, None])).float()
        burst = burst + m * torch.randn_like(y) * rms * torch.empty(B, 1, device=DEV).uniform_(0.5, 4)
    y = y + burst * (torch.rand(B, 1, device=DEV) < 0.4).float()
    return torch.where(sel[:, None], y, x)


def playback(x, p=0.3, bg=None):
    """Simulate playing audio through a small speaker into a laptop mic (live demo / real mic channel).
    Per sample with prob p: speaker band-pass (lose bass <150-500 Hz and top >4-8 kHz), small-room reverb,
    mic AGC / compressor that flattens transients, soft clipping, plus mic noise or room background (fan)."""
    B, N = x.shape
    sel = torch.rand(B, device=DEV) < p
    if not sel.any():
        return x
    y = x[sel]; b = len(y)
    # speaker + mic frequency response (smooth 2nd/4th-order slopes, random corners)
    Fq = torch.fft.rfftfreq(N, 1 / SR, device=DEV)[None]
    lo = torch.empty(b, 1, device=DEV).uniform_(150, 500); hi = torch.empty(b, 1, device=DEV).uniform_(4000, 8000)
    H = 1 / torch.sqrt(1 + (lo / (Fq + 1)) ** 4) / torch.sqrt(1 + (Fq / hi) ** 4)
    # small room: direct path + exponentially decaying noise tail (RT60 ~0.1-0.5 s)
    L = 8000
    t = torch.arange(L, device=DEV)[None].float() / SR
    rt = torch.empty(b, 1, device=DEV).uniform_(0.1, 0.5)
    ir = torch.randn(b, L, device=DEV) * torch.exp(-6.9 * t / rt) * torch.empty(b, 1, device=DEV).uniform_(0.05, 0.3)
    ir[:, 0] = 1.0
    n2 = N + L
    Y = torch.fft.rfft(y, n2) * torch.fft.rfft(ir, n2)
    y = torch.fft.irfft(Y, n2)[:, :N]
    y = torch.fft.irfft(torch.fft.rfft(y) * H, N)
    # mic AGC / compressor: 20-80 ms envelope, ratio 2-6, then soft clip
    win = int(SR * 0.04)
    env = F.avg_pool1d(y.pow(2)[:, None], win, 1, win // 2, count_include_pad=False)[:, 0, :N].sqrt() + 1e-4
    ref = env.mean(1, keepdim=True)
    ratio = torch.empty(b, 1, device=DEV).uniform_(2, 6)
    y = y * (env / ref).pow(1 / ratio - 1)
    y = y / (y.abs().amax(1, keepdim=True) + 1e-6) * torch.empty(b, 1, device=DEV).uniform_(0.3, 1.0)
    drive = torch.empty(b, 1, device=DEV).uniform_(1, 4)
    y = torch.tanh(y * drive) / torch.tanh(drive)
    # background: own room noise (fan) if available, else mic hiss; 5-30 dB SNR
    rms = y.pow(2).mean(1, keepdim=True).sqrt() + 1e-6
    if bg is not None and len(bg):
        nb = i16(bg[torch.randint(0, len(bg), (b,), device=DEV)])
        nb = roll_batch(nb)
    else:
        nb = torch.randn_like(y)
    nb = nb / (nb.pow(2).mean(1, keepdim=True).sqrt() + 1e-6)
    y = y + nb * rms / 10 ** (torch.empty(b, 1, device=DEV).uniform_(5, 30) / 20)
    out = x.clone(); out[sel] = y
    return out


def gaps_splices(x, p=0.3):
    """Field-recording artefacts on ANY class (so a gap is not mistaken for a blast). Per sample with prob p, one of:
    1-3 full-band dropouts of 20-300 ms (to ~-50 dB, not digital zero), an abrupt +-6..15 dB level jump, or a hard
    splice to another part of the same clip. Labels are unchanged."""
    B, N = x.shape
    sel = torch.rand(B, device=DEV) < p
    if not sel.any():
        return x
    y = x.clone()
    kind = torch.randint(0, 3, (B,), device=DEV)
    ar = torch.arange(N, device=DEV)[None]
    rms = x.pow(2).mean(1, keepdim=True).sqrt() + 1e-6
    # dropouts
    mute = torch.zeros_like(x, dtype=torch.bool)
    for k in range(3):
        L = (torch.empty(B, device=DEV).uniform_(0.02, 0.3) * SR).long()
        t0 = (torch.rand(B, device=DEV) * (N - L)).long()
        use = torch.rand(B, device=DEV) < (1.0 if k == 0 else 0.4)
        mute |= ((ar >= t0[:, None]) & (ar < (t0 + L)[:, None]) & use[:, None])
    yd = torch.where(mute, 0.003 * y + torch.randn_like(y) * rms * 0.003, y)
    # level jump at a random point
    t1 = (torch.rand(B, device=DEV) * N).long()[:, None]
    g = 10 ** (torch.empty(B, 1, device=DEV).uniform_(6, 15) * torch.where(torch.rand(B, 1, device=DEV) < 0.5, -1.0, 1.0) / 20)
    yj = torch.where(ar >= t1, y * g, y)
    # hard splice: after t1 continue from a different offset of the same clip
    ys = torch.where(ar >= t1, roll_batch(y), y)
    out = torch.where((kind == 0)[:, None], yd, torch.where((kind == 1)[:, None], yj, ys))
    return torch.where(sel[:, None], out, x)


def pulse_train(x, p=0.3):
    """Pulse-train drone (as field clips c5_0030 / c5_0006): the drone sound comes in sharp bursts at 2-12 Hz, each burst
    with a broadband click component (vertical stripes in the spectrogram). Applied per sample with prob p; label stays drone."""
    B, N = x.shape
    sel = torch.rand(B, device=DEV) < p
    if not sel.any():
        return x
    t = torch.arange(N, device=DEV)[None].float() / SR
    f = torch.exp(torch.empty(B, 1, device=DEV).uniform_(np.log(2), np.log(12)))
    drift = 1 + 0.08 * torch.sin(2 * np.pi * torch.empty(B, 1, device=DEV).uniform_(0.1, 0.5) * t)
    ph = 2 * np.pi * torch.cumsum(f * drift, 1) / SR
    sharp = torch.empty(B, 1, device=DEV).uniform_(6, 40)
    env = (0.5 + 0.5 * torch.cos(ph)) ** sharp
    depth = torch.empty(B, 1, device=DEV).uniform_(0.5, 0.95)
    rms = x.pow(2).mean(1, keepdim=True).sqrt() + 1e-6
    click = torch.randn_like(x) * env ** 4 * rms * torch.empty(B, 1, device=DEV).uniform_(0.5, 3.0)
    y = x * (1 - depth + depth * env) + click * (torch.rand(B, 1, device=DEV) < 0.7).float()
    y = y * (rms / (y.pow(2).mean(1, keepdim=True).sqrt() + 1e-6))
    return torch.where(sel[:, None], y, x)


class Sampler:
    """Builds mixed batches of (wave, class_target(-100=unknown), wake_target, weight)."""

    def __init__(self, Xl, yl, P, bs, frac, snr=(-10, 15), deg_p=0.8, field_fg=0.5, hardneg_frac=0.4, playback_p=0.0, expl_frac=0.0,
                 pulse_p=0.0, veh_frac=0.0):
        self.Xl, self.yl, self.P, self.bs, self.frac = Xl, yl, P, bs, frac
        self.snr, self.deg_p, self.field_fg, self.hardneg_frac = snr, deg_p, field_fg, hardneg_frac
        self.playback_p, self.expl_frac, self.pulse_p = playback_p, expl_frac, pulse_p
        self.veh_frac = veh_frac
        self.veh_idx = (yl == CLS2IDX["vehicle_mechanical"]).nonzero().squeeze(1)   # labelled vehicle clips (this fold)
        self.amb_idx = (yl == CLS2IDX["ambient_outdoor"]).nonzero().squeeze(1)      # labelled ambient clips (this fold)
        self.ex_idx = (yl == CLS2IDX["explosion"]).nonzero().squeeze(1)   # labelled explosion clips (this fold only)
        self.bg_idx = (yl != 0).nonzero().squeeze(1)          # labelled non-drone clips as mixing backgrounds
        self.dr_idx = (yl == 0).nonzero().squeeze(1)

    def labelled(self, n):
        i = torch.randint(0, len(self.Xl), (n,), device=DEV)
        x = roll_batch(self.Xl[i])
        y = self.yl[i]
        # with p=0.3 add a second same-class clip at -10..0 dB (within-class mixup in waveform domain)
        j = torch.randint(0, len(self.Xl), (n,), device=DEV)
        same = (self.yl[j] == y) & (torch.rand(n, device=DEV) < 0.3)
        x2 = mix_at_snr(x, roll_batch(self.Xl[j]), torch.empty(n, device=DEV).uniform_(-10, 0))
        x = torch.where(same[:, None], x2, x)
        return x, y, (y == 0).float()

    def background(self, n):
        """Random non-drone background: labelled non-drone clip, ESC clip, or DADS no-drone."""
        # 50% real field backgrounds, 25% ESC, 25% DADS no-drone (external ones degraded to field-like)
        u = torch.rand(n, device=DEV)
        out = roll_batch(self.Xl[self.bg_idx[torch.randint(0, len(self.bg_idx), (n,), device=DEV)]])
        if self.P:
            e = degrade(roll_batch(i16(self.P["esc"][torch.randint(0, len(self.P["esc"]), (n,), device=DEV)])), self.deg_p)
            d = degrade(roll_batch(i16(self.P["nodrone"][torch.randint(0, len(self.P["nodrone"]), (n,), device=DEV)])), self.deg_p)
            out = torch.where(((u >= 0.5) & (u < 0.75))[:, None], e, out)
            out = torch.where((u >= 0.75)[:, None], d, out)
            if "hardneg" in self.P:                            # 15% own hard negatives (e.g. laptop fan) so drones are learnt over them too
                h = roll_batch(i16(self.P["hardneg"][torch.randint(0, len(self.P["hardneg"]), (n,), device=DEV)]))
                h = h * rand_gain_db(n, -12, 6)[:, None]
                out = torch.where(((u >= 0.5) & (u < 0.65))[:, None], h, out)
        return out

    def drone_mix(self, n):
        """Drone (external if available, else labelled drone clip) over a background at -5..20 dB SNR."""
        field = self.Xl[self.dr_idx[torch.randint(0, len(self.dr_idx), (n,), device=DEV)]]
        use_field = torch.rand(n, device=DEV) < (self.field_fg if self.P else 1.0)
        lo, hi = self.snr
        if self.P:
            ext = i16(self.P["drone"][torch.randint(0, len(self.P["drone"]), (n,), device=DEV)])
            if self.pulse_p:
                ext = pulse_train(ext, self.pulse_p)
            fg = torch.where(use_field[:, None], field, ext)
        else:
            fg = field
        # field drone clips already contain their own background, so they go in louder (0..20 dB)
        snr = torch.where(use_field, torch.empty(n, device=DEV).uniform_(0, 20), torch.empty(n, device=DEV).uniform_(lo, hi))
        x = mix_at_snr(self.background(n), roll_batch(fg), snr)
        if self.P:                                             # external-drone mixtures go through the "field channel"
            x = torch.where(use_field[:, None], x, degrade(x, self.deg_p))
        return x, torch.zeros(n, dtype=torch.long, device=DEV), torch.ones(n, device=DEV)

    def external_neg(self, n):
        """ESC (labelled) or DADS no-drone (class unknown), wake=0."""
        ne = n // 2
        ie = torch.randint(0, len(self.P["esc"]), (ne,), device=DEV)
        xe = roll_batch(i16(self.P["esc"][ie]))
        xd = roll_batch(i16(self.P["nodrone"][torch.randint(0, len(self.P["nodrone"]), (n - ne,), device=DEV)]))
        y = torch.cat([self.P["esc"].y[ie], torch.full((n - ne,), IGNORE, device=DEV)])
        x = degrade(torch.cat([xe, xd]), self.deg_p)
        if "hardneg" in self.P:                                # replace a share with own hard negatives, wake=0, class ambient_outdoor
            nh = int(round(n * self.hardneg_frac))
            if nh:
                h = roll_batch(i16(self.P["hardneg"][torch.randint(0, len(self.P["hardneg"]), (nh,), device=DEV)]))
                x = torch.cat([x[:n - nh], h * rand_gain_db(nh, -12, 6)[:, None]])
                y = torch.cat([y[:n - nh], torch.full((nh,), CLS2IDX["ambient_outdoor"], device=DEV)])
        return x, y, torch.zeros(n, device=DEV)

    def vehicle_mix(self, n):
        """vehicle_mechanical over an ambient_outdoor-only background at 0..20 dB: 70% external (FSD50K/ESC, degraded),
        30% labelled field vehicle clips. Teaches vehicle rumble vs plain background; class=vehicle_mechanical, wake=0."""
        ev = (self.P["esc"].y == CLS2IDX["vehicle_mechanical"]).nonzero().squeeze(1)
        ea = (self.P["esc"].y == CLS2IDX["ambient_outdoor"]).nonzero().squeeze(1)
        fg = degrade(i16(self.P["esc"][ev[torch.randint(0, len(ev), (n,), device=DEV)]]), self.deg_p)
        if len(self.veh_idx):
            fv = self.Xl[self.veh_idx[torch.randint(0, len(self.veh_idx), (n,), device=DEV)]]
            fg = torch.where((torch.rand(n, device=DEV) < 0.3)[:, None], fv, fg)
        bg = degrade(i16(self.P["esc"][ea[torch.randint(0, len(ea), (n,), device=DEV)]]), self.deg_p)
        if len(self.amb_idx):
            fa = self.Xl[self.amb_idx[torch.randint(0, len(self.amb_idx), (n,), device=DEV)]]
            bg = torch.where((torch.rand(n, device=DEV) < 0.5)[:, None], fa, bg)
        if "hardneg" in self.P:
            h = i16(self.P["hardneg"][torch.randint(0, len(self.P["hardneg"]), (n,), device=DEV)])
            bg = torch.where((torch.rand(n, device=DEV) < 0.2)[:, None], h, bg)
        x = mix_at_snr(roll_batch(bg), roll_batch(fg), torch.empty(n, device=DEV).uniform_(0, 20))
        return x, torch.full((n,), CLS2IDX["vehicle_mechanical"], dtype=torch.long, device=DEV), torch.zeros(n, device=DEV)

    def explosion_mix(self, n):
        """Synthetic explosions: a real blast (labelled field clip or ESC fireworks) dropped at a random time into a random
        background (field ambience, ESC/DADS, own room noise) at 0..25 dB, sometimes twice; class=explosion, wake=0."""
        src = self.Xl[self.ex_idx[torch.randint(0, len(self.ex_idx), (n,), device=DEV)]]
        if self.P and "esc" in self.P:
            esc_ex = (self.P["esc"].y == CLS2IDX["explosion"]).nonzero().squeeze(1)
            if len(esc_ex):
                e = degrade(i16(self.P["esc"][esc_ex[torch.randint(0, len(esc_ex), (n,), device=DEV)]]), self.deg_p)
                src = torch.where((torch.rand(n, device=DEV) < 0.5)[:, None], e, src)
        fg = roll_batch(src)
        two = torch.rand(n, device=DEV) < 0.25                  # occasionally a second blast in the same window
        fg = fg + torch.where(two[:, None], roll_batch(src) * rand_gain_db(n, -12, 0)[:, None], torch.zeros_like(fg))
        bg = self.background(n)
        if self.P and "hardneg" in self.P:
            h = roll_batch(i16(self.P["hardneg"][torch.randint(0, len(self.P["hardneg"]), (n,), device=DEV)]))
            bg = torch.where((torch.rand(n, device=DEV) < 0.25)[:, None], h, bg)
        x = mix_at_snr(bg, fg, torch.empty(n, device=DEV).uniform_(0, 25))
        return x, torch.full((n,), CLS2IDX["explosion"], dtype=torch.long, device=DEV), torch.zeros(n, device=DEV)

    def batch(self):
        for v in self.P.values():
            if isinstance(v, Pool):
                v.tick()
        f = self.frac                                           # fractions: labelled, drone-mix, external-neg
        nl = int(self.bs * f[0]); nd = int(self.bs * f[1]); ne = self.bs - nl - nd if self.P else 0
        nl = self.bs - nd - ne
        nx = int(round(self.bs * self.expl_frac)) if len(self.ex_idx) else 0
        nv = int(round(self.bs * self.veh_frac)) if (self.P and "esc" in self.P) else 0
        nl -= nx                                                 # explosion mixes take their share from the labelled part;
                                                                 # vehicle mixes are extra rows on top, so labelled/drone shares stay intact
        parts = [self.labelled(nl), self.drone_mix(nd)] + ([self.external_neg(ne)] if ne else []) + ([self.explosion_mix(nx)] if nx else [])
        parts += [self.vehicle_mix(nv)] if nv else []
        x = torch.cat([p[0] for p in parts]); y = torch.cat([p[1] for p in parts]); w = torch.cat([p[2] for p in parts])
        src = torch.cat([torch.full((len(p[0]),), k, device=DEV) for k, p in enumerate(parts)])
        if self.playback_p:                                      # speaker -> room -> laptop-mic channel (live demo robustness)
            x = playback(x, self.playback_p, self.P.get("hardneg") if self.P else None)
        x = x * rand_gain_db(len(x), -6, 6)[:, None]
        return x, y, w, src


def crop_batch(x, y, win):
    """Random win-sample crop of each 5 s training wave. Explosion rows are cropped so the loudest 25 ms frame
    (the blast) lands inside the window, 0.15 s from either edge, so the label stays true."""
    B, N = x.shape
    if win >= N:
        return x
    start = torch.randint(0, N - win + 1, (B,), device=DEV)
    ex = y == CLS2IDX["explosion"]
    if ex.any():
        fr = 400
        e = x[ex, :N // fr * fr].reshape(ex.sum(), -1, fr).pow(2).mean(2)
        peak = e.argmax(1) * fr + fr // 2
        margin = int(0.15 * SR)
        off = torch.randint(margin, win - margin, (int(ex.sum()),), device=DEV)
        start[ex] = (peak - off).clamp(0, N - win)
    idx = start[:, None] + torch.arange(win, device=DEV)[None]
    return torch.gather(x, 1, idx)


def window_batch(X, win, hop):
    """[n, N] clips -> [n*K, win] sliding windows (K per clip)."""
    N = X.shape[1]
    if win >= N:
        return X, 1
    starts = list(range(0, N - win + 1, hop))
    if starts[-1] != N - win:
        starts.append(N - win)
    W = torch.stack([X[:, s:s + win] for s in starts], 1)
    return W.reshape(-1, win), len(starts)


def spec_augment(S):
    B, _, H, W = S.shape
    S = S.clone()
    for _ in range(2):
        w = torch.randint(0, 25, (B,), device=DEV); t0 = (torch.rand(B, device=DEV) * (W - w)).long()
        ar = torch.arange(W, device=DEV)[None]
        m = (ar >= t0[:, None]) & (ar < (t0 + w)[:, None])
        S = torch.where(m[:, None, None, :], S.mean(dim=(1, 2, 3), keepdim=True), S)
    f = torch.randint(0, 21, (B,), device=DEV); f0 = (torch.rand(B, device=DEV) * (H - f)).long()
    ar = torch.arange(H, device=DEV)[None]
    m = (ar >= f0[:, None]) & (ar < (f0 + f)[:, None])
    S = torch.where(m[:, None, :, None], S.mean(dim=(1, 2, 3), keepdim=True), S)
    return S


# ----------------------------------------------------------------------------- train / eval
@torch.no_grad()
def predict(net, spec, X, win=None):
    """Clip-level probs. With win < clip length, slides win-sample windows and aggregates (common.aggregate_windows)."""
    net.eval()
    W, K = window_batch(X, win or X.shape[1], int(SR * EVAL_HOP_SEC))
    cps, wps = [], []
    for i in range(0, len(W), 256):
        cl, wl = net(W[i:i + 256] if net.wave_input else spec(W[i:i + 256]))
        cps.append(F.softmax(cl, 1)); wps.append(torch.sigmoid(wl))
    cp = torch.cat(cps).cpu().numpy().reshape(len(X), K, 4); wp = torch.cat(wps).cpu().numpy().reshape(len(X), K)
    out = [aggregate_windows(cp[i], wp[i]) for i in range(len(X))]
    return np.stack([o[0] for o in out]), np.array([o[1] for o in out])


def train_one(Xl, yl, P, args, seed, X_eval=None, eval_every=100):
    torch.manual_seed(seed); np.random.seed(seed)
    net = Net(backbone=args.backbone).to(DEV)
    spec = TorchSpectrogram(DEV)
    sampler = Sampler(Xl, yl, P, args.bs, args.frac, snr=tuple(args.snr), deg_p=args.degrade, field_fg=args.field_fg,
                      hardneg_frac=args.hardneg_frac, playback_p=args.playback, expl_frac=args.expl_frac,
                      pulse_p=args.pulse, veh_frac=args.veh_frac)
    bb = [p for p in net.features.parameters() if p.requires_grad] + (list(net.pre_neck.parameters()) if net.pre_neck is not None else [])
    params = [{"params": bb, "lr": args.lr_backbone},
              {"params": list(net.neck.parameters()) + list(net.cls_head.parameters()) + list(net.wake_head.parameters()), "lr": args.lr_head}]
    opt = torch.optim.AdamW(params, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[args.lr_backbone, args.lr_head], total_steps=args.steps, pct_start=0.1)
    counts = torch.bincount(yl, minlength=4).float()
    cls_w = (counts.sum() / (4 * counts)).to(DEV)
    win = int(round(args.win * SR))
    curve = []
    for step in range(1, args.steps + 1):
        net.train()
        x, y, w, src = sampler.batch()
        x = crop_batch(x, y, win)
        if args.gaps:
            x = gaps_splices(x, args.gaps)
        if net.wave_input:
            cl, wl = net(x, aug=True)
        else:
            with torch.no_grad():
                S = spec_augment(spec(x))
            cl, wl = net(S)
        sw = torch.where(src == 0, args.real_weight, 1.0)           # up-weight real labelled clips
        lc = F.cross_entropy(cl, y, weight=cls_w, ignore_index=IGNORE, label_smoothing=0.1, reduction="none")
        lw = F.binary_cross_entropy_with_logits(wl, w, reduction="none")
        known = (y != IGNORE).float()
        loss = (lc * sw * known).sum() / (sw * known).sum() + (lw * sw).sum() / sw.sum()
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        if X_eval is not None and step % eval_every == 0:
            curve.append((step,) + predict(net, spec, X_eval, win))
    return net, curve


def best_threshold(p, y):
    cands = np.unique(np.concatenate([[0.0, 1.0], p])); mids = (cands[:-1] + cands[1:]) / 2
    sc = [(f1_score(y, p >= t, zero_division=0), t) for t in mids]
    top = max(s for s, _ in sc)
    return float(max([t for s, t in sc if s == top], key=lambda t: np.min(np.abs(p - t)))), top


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cv", action="store_true"); ap.add_argument("--final", action="store_true")
    ap.add_argument("--tag", default="run"); ap.add_argument("--no-external", action="store_true")
    ap.add_argument("--steps", type=int, default=2000); ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr-backbone", type=float, default=3e-4); ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--frac", type=float, nargs=3, default=[0.5, 0.25, 0.25], help="labelled / drone-mix / external-neg")
    ap.add_argument("--real-weight", type=float, default=2.0)
    ap.add_argument("--snr", type=float, nargs=2, default=[-10, 15], help="drone-over-background SNR range (dB)")
    ap.add_argument("--degrade", type=float, default=0.8, help="prob. of field-channel degradation on external audio")
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--field-fg", type=float, default=0.5, help="share of synthetic drones using real field drone clips as foreground")
    ap.add_argument("--folds", type=int, default=4); ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--backbone", choices=list(BACKBONES), default="small", help="MobileNetV3 size (ImageNet-pretrained)")
    ap.add_argument("--expl-frac", type=float, default=0.12, help="share of each batch that is a synthetic explosion mix (0 = off)")
    ap.add_argument("--playback", type=float, default=0.3, help="prob. per sample of simulated speaker->room->laptop-mic channel (0 = off)")
    ap.add_argument("--hardneg-frac", type=float, default=0.4, help="share of external-neg samples taken from data/pools/hardneg.npy (if present)")
    ap.add_argument("--gaps", type=float, default=0.0, help="prob. per sample of dropout / level-jump / splice artefacts")
    ap.add_argument("--pulse", type=float, default=0.0, help="prob. per external drone of pulse-train (engine) modulation")
    ap.add_argument("--veh-frac", type=float, default=0.0, help="share of each batch that is a vehicle_mechanical-over-ambient mix (0 = off)")
    ap.add_argument("--pools", type=str, default=None, help="pool folder (default data/pools)")
    ap.add_argument("--win", type=float, default=2.0, help="analysis window in seconds (training crops, CV windows)")
    ap.add_argument("--threshold", type=float, default=None, help="final mode: wake threshold (from CV)")
    args = ap.parse_args()
    out = M1 / "runs" / args.tag; out.mkdir(parents=True, exist_ok=True)
    json.dump(vars(args), open(out / "args.json", "w"), indent=2)

    rows = load_split("train") + load_split("valid")
    Xl = torch.tensor(np.stack([fit_length(read_audio(r["wav"])) for r in rows]), device=DEV)
    yl = torch.tensor([CLS2IDX[r["sound_class"]] for r in rows], device=DEV)
    P = {} if args.no_external else load_pools(True, Path(args.pools) if args.pools else None)
    print(f"device {DEV} | labelled {len(rows)} | external {{{', '.join(f'{k}: {len(v)}' for k, v in P.items() if k != 'esc_y')}}}", flush=True)
    y_np = yl.cpu().numpy()

    if args.cv:
        rskf = RepeatedStratifiedKFold(n_splits=args.folds, n_repeats=args.repeats, random_state=0)
        oof = {}                                                     # step -> (cls probs [R,N,4], wake [R,N])
        t0 = time.time()
        for k, (tr, te) in enumerate(rskf.split(np.zeros(len(y_np)), y_np)):
            rep = k // args.folds
            tr_t, te_t = torch.tensor(tr, device=DEV), torch.tensor(te, device=DEV)
            _, curve = train_one(Xl[tr_t], yl[tr_t], P, args, seed=k, X_eval=Xl[te_t], eval_every=args.eval_every)
            for step, cp, wp in curve:
                d = oof.setdefault(step, (np.zeros((args.repeats, len(y_np), 4)), np.zeros((args.repeats, len(y_np)))))
                d[0][rep, te] = cp; d[1][rep, te] = wp
            print(f"fold {k+1}/{args.folds*args.repeats} done ({time.time()-t0:.0f}s)", flush=True)
        res = []
        yw = (y_np == 0).astype(int)
        for step, (cp, wp) in sorted(oof.items()):
            accs = [np.mean(cp[r].argmax(1) == y_np) for r in range(args.repeats)]
            f1s = [f1_score(yw, wp[r] >= 0.5) for r in range(args.repeats)]
            thr, f1t = best_threshold(wp.mean(0), yw)
            pcls = [float(np.mean([np.mean(cp[r].argmax(1)[y_np == c] == c) for r in range(args.repeats)])) for c in range(4)]
            res.append(dict(step=step, acc=float(np.mean(accs)), acc_sd=float(np.std(accs)), wake_f1_05=float(np.mean(f1s)),
                            thr=thr, wake_f1_thr=float(f1t), drone_recall_05=float(np.mean([(wp[r][yw == 1] >= .5).mean() for r in range(args.repeats)])),
                            false_wakes_05=float(np.mean([(wp[r][yw == 0] >= .5).sum() for r in range(args.repeats)])), per_class_acc=pcls))
            print(f"step {step:5d}  acc {res[-1]['acc']:.3f}±{res[-1]['acc_sd']:.3f}  wakeF1@0.5 {res[-1]['wake_f1_05']:.3f}  "
                  f"best thr {thr:.2f} -> F1 {f1t:.3f}  drone recall {res[-1]['drone_recall_05']:.2f}  "
                  f"false wakes {res[-1]['false_wakes_05']:.1f}/{(yw == 0).sum()}  per-class {' '.join(f'{v:.2f}' for v in pcls)}")
        json.dump(res, open(out / "cv_curve.json", "w"), indent=1)
        np.savez(out / "cv_oof.npz", **{f"s{s}_cls": v[0] for s, v in oof.items()}, **{f"s{s}_wake": v[1] for s, v in oof.items()}, y=y_np)

    if args.final:
        for s in range(args.seeds):
            net, _ = train_one(Xl, yl, P, args, seed=100 + s)
            torch.save({"state_dict": net.state_dict(), "backbone": args.backbone, "win_sec": args.win, "wake_threshold": args.threshold, "classes": CLASSES,
                        "args": vars(args)}, out / f"seed{s}.pt")
            print(f"saved {out / f'seed{s}.pt'}", flush=True)


if __name__ == "__main__":
    main()
