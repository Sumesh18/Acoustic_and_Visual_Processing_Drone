"""AudioSet-pretrained MobileNetV3 (EfficientAT mn10_as, mAP 0.471) with its native log-mel front end built
into the model, so the ONNX takes the raw 16 kHz waveform and train / predict / live use identical features.

Front end = EfficientAT AugmentMelSTFT (eval mode): 32 kHz, pre-emphasis 0.97, Hann(800, symmetric),
n_fft 1024, hop 320 (10 ms), 128 kaldi mel bins 0..15 kHz, log(x+1e-5), (x+4.5)/5.
Our audio is 16 kHz, so it is upsampled 2x first (FIR); the mel bins above 8 kHz are then near-empty.
STFT is a strided conv1d with a fixed DFT basis -> exports to plain ONNX Conv ops.
"""
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import ROOT

EAT = ROOT / "models" / "EfficientAT"
MN_WEIGHTS = EAT / "resources" / "mn10_as_mAP_471.pt"
SR_MN, N_FFT, WIN, HOP, N_MELS, FMAX = 32000, 1024, 800, 320, 128, 15000.0


def _mel_basis():
    import torchaudio
    mb, _ = torchaudio.compliance.kaldi.get_mel_banks(N_MELS, N_FFT, SR_MN, 0.0, FMAX, vtln_low=100.0, vtln_high=-500.0,
                                                      vtln_warp_factor=1.0)
    return F.pad(mb, (0, 1)).float()                                   # [128, 513]


class LogMelFrontend(nn.Module):
    def __init__(self):
        super().__init__()
        from scipy.signal import firwin
        h = firwin(63, 0.5) * 2.0                                      # 2x interpolation low-pass (cut at 8 kHz @ 32 kHz)
        self.register_buffer("up", torch.tensor(h, dtype=torch.float32).view(1, 1, -1))
        win = torch.zeros(N_FFT)
        off = (N_FFT - WIN) // 2
        win[off:off + WIN] = torch.hann_window(WIN, periodic=False)    # torch.stft centres a short window in n_fft
        n = torch.arange(N_FFT).float(); k = torch.arange(N_FFT // 2 + 1).float()
        ang = 2 * np.pi * k[:, None] * n[None, :] / N_FFT
        basis = torch.cat([torch.cos(ang), -torch.sin(ang)]) * win[None]
        self.register_buffer("dft", basis.unsqueeze(1))                # [1026, 1, 1024]
        self.register_buffer("mel", _mel_basis())

    def forward(self, x):                                              # x [B, N] at 16 kHz
        B, N = x.shape
        z = torch.stack([x, torch.zeros_like(x)], -1).reshape(B, 2 * N)   # zero-insert (export-friendly)
        y = F.conv1d(z.unsqueeze(1), self.up, padding=31)                 # [B,1,2N] at 32 kHz
        y = torch.cat([y[..., :1], y[..., 1:] - 0.97 * y[..., :-1]], -1)[..., 1:]   # pre-emphasis (length 2N-1, as EAT)
        y = F.pad(y, (N_FFT // 2, N_FFT // 2), mode="reflect")
        S = F.conv1d(y, self.dft, stride=HOP)                          # [B, 1026, T]
        re, im = S[:, :N_FFT // 2 + 1], S[:, N_FFT // 2 + 1:]
        P = re * re + im * im
        M = torch.matmul(self.mel, P)
        return ((torch.log(M + 1e-5) + 4.5) / 5.0).unsqueeze(1)        # [B,1,128,T]


def mn10_backbone(pretrained=True):
    """EfficientAT MN (width 1.0). Returns (features, neck) where neck is the pretrained 960->1280 projection."""
    if str(EAT) not in sys.path:
        sys.path.insert(0, str(EAT))
    import os
    cwd = os.getcwd(); os.chdir(EAT)                                   # helpers.utils reads metadata/ relative to cwd
    try:
        from models.mn.model import get_model
    finally:
        os.chdir(cwd)
    m =get_model(num_classes=527, pretrained_name=None, width_mult=1.0, head_type="mlp")
    if pretrained:
        sd = torch.load(MN_WEIGHTS, map_location="cpu", weights_only=True)
        m.load_state_dict(sd)
    neck = nn.Sequential(*list(m.classifier.children())[:4])          # pool, flatten, Linear(960,1280), Hardswish
    return m.features, neck, 1280
