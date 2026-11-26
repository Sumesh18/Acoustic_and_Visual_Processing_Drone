"""PANNs Cnn14_16k (AudioSet mAP 0.438, Kong et al. 2020) with its log-mel front end built into the model, so the
ONNX takes the raw 16 kHz waveform. Re-implemented without torchlibrosa (same maths, verified against it):

Front end = torchlibrosa Spectrogram + LogmelFilterBank as used by Cnn14_16k: n_fft 512, hop 160 (10 ms), periodic
Hann, centre/reflect padding, power spectrum, librosa Slaney mel 64 bins 50..8000 Hz, 10*log10(max(x, 1e-10)).
Backbone = bn0 over mel bins, 6 VGG-style ConvBlocks, mean over freq, max+mean over time, fc1 + ReLU -> 2048-d.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import ROOT

PANNS = ROOT / "models" / "panns"
CNN14_WEIGHTS = PANNS / "Cnn14_16k_mAP=0.438.pth"
SR, N_FFT, HOP, N_MELS, FMIN, FMAX = 16000, 512, 160, 64, 50.0, 8000.0


def slaney_mel(sr=SR, n_fft=N_FFT, n_mels=N_MELS, fmin=FMIN, fmax=FMAX):
    """= librosa.filters.mel(sr, n_fft, n_mels, fmin, fmax) (htk=False, norm='slaney'), shape [n_mels, n_fft//2+1]."""
    def hz2mel(f):
        f = np.asanyarray(f, dtype=np.float64)
        lin = 1000.0 / (200.0 / 3)
        return np.where(f >= 1000.0, lin + np.log(np.maximum(f, 1e-10) / 1000.0) / (np.log(6.4) / 27.0), f / (200.0 / 3))

    def mel2hz(m):
        m = np.asanyarray(m, dtype=np.float64)
        lin = 1000.0 / (200.0 / 3)
        return np.where(m >= lin, 1000.0 * np.exp((np.log(6.4) / 27.0) * (m - lin)), (200.0 / 3) * m)

    fftfreqs = np.linspace(0, sr / 2, 1 + n_fft // 2)
    mel_f = mel2hz(np.linspace(hz2mel(fmin), hz2mel(fmax), n_mels + 2))
    fdiff = np.diff(mel_f)
    ramps = mel_f[:, None] - fftfreqs[None, :]
    w = np.maximum(0, np.minimum(-ramps[:-2] / fdiff[:-1, None], ramps[2:] / fdiff[1:, None]))
    w *= (2.0 / (mel_f[2:n_mels + 2] - mel_f[:n_mels]))[:, None]
    return w.astype(np.float32)


class PannsLogMel(nn.Module):
    """[B, N] 16 kHz -> [B, 1, 64, T] log-mel (dB). STFT as a strided conv1d with a fixed DFT basis (ONNX friendly)."""

    def __init__(self):
        super().__init__()
        n = torch.arange(N_FFT).float(); k = torch.arange(N_FFT // 2 + 1).float()
        win = 0.5 - 0.5 * torch.cos(2 * np.pi * n / N_FFT)                       # periodic Hann (librosa fftbins=True)
        ang = 2 * np.pi * k[:, None] * n[None, :] / N_FFT
        self.register_buffer("dft", (torch.cat([torch.cos(ang), -torch.sin(ang)]) * win[None]).unsqueeze(1))
        self.register_buffer("mel", torch.from_numpy(slaney_mel()))           # [64, 257]

    def forward(self, x):
        y = F.pad(x.unsqueeze(1), (N_FFT // 2, N_FFT // 2), mode="reflect")
        S = F.conv1d(y, self.dft, stride=HOP)                                  # [B, 514, T]
        re, im = S[:, :N_FFT // 2 + 1], S[:, N_FFT // 2 + 1:]
        M = torch.matmul(self.mel, re * re + im * im)                          # [B, 64, T]
        return (10.0 * torch.log10(torch.clamp(M, min=1e-10))).unsqueeze(1)


class ConvBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, 1, 1, bias=False)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout); self.bn2 = nn.BatchNorm2d(cout)

    def forward(self, x, pool=(2, 2)):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        return F.avg_pool2d(x, kernel_size=pool)


class Cnn14Backbone(nn.Module):
    """Input [B, 1, 64(mel), T] (our orientation, so the shared SpecAugment masks mel/time correctly) -> [B, 2048]."""

    def __init__(self):
        super().__init__()
        self.bn0 = nn.BatchNorm2d(64)
        ch = [1, 64, 128, 256, 512, 1024, 2048]
        for i in range(6):
            setattr(self, f"conv_block{i + 1}", ConvBlock(ch[i], ch[i + 1]))
        self.fc1 = nn.Linear(2048, 2048)
        self.drop = nn.Dropout(0.2)

    def forward(self, x):
        x = self.bn0(x.transpose(1, 2)).transpose(1, 2)                        # BN over the 64 mel bins (as PANNs)
        x = x.transpose(2, 3)                                                  # -> [B, 1, T, 64] (PANNs layout)
        for i in range(1, 7):
            x = self.drop(getattr(self, f"conv_block{i}")(x, (2, 2) if i < 6 else (1, 1)))
        x = x.mean(3)                                                          # over freq
        x = x.amax(2) + x.mean(2)                                              # over time
        return F.relu(self.fc1(F.dropout(x, 0.5, self.training)))


def cnn14_backbone(pretrained=True):
    m = Cnn14Backbone()
    if pretrained:
        sd = torch.load(CNN14_WEIGHTS, map_location="cpu", weights_only=False)["model"]
        sd = {k: v for k, v in sd.items() if not k.startswith(("spectrogram_extractor", "logmel_extractor", "fc_audioset"))}
        missing, unexpected = m.load_state_dict(sd, strict=False)
        assert not unexpected and not [k for k in missing if "num_batches" not in k], (missing, unexpected)
    return m, 2048
