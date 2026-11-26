"""audio_detector shared utilities: paths, labels, audio I/O, exact dataset spectrogram (NumPy + Torch/GPU)."""
import json
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]          # "Echo Sight" folder
M1 = Path(__file__).resolve().parent                # audio_detector
DATA = M1 / "data"
CLASSES = ["drone_buzz", "vehicle_mechanical", "explosion", "ambient_outdoor"]
CLS2IDX = {c: i for i, c in enumerate(CLASSES)}
SR = 16000
CLIP_SAMPLES = SR * 5                                # dataset clips are 5 s
WIN_SEC = 2.0                                         # model analysis window (was 5 s)
N_SAMPLES = int(SR * WIN_SEC)
EVAL_HOP_SEC = 0.5                                    # hop when sliding windows over a longer clip

# Spectrogram recipe recovered from the provided WAV/PNG pairs (pixel corr 1.000, identical model outputs):
N_FFT, HOP, N_MELS, FMIN, FMAX, TOP_DB = 1024, 256, 128, 50.0, 8000.0, 80.0


def load_split(split):
    rows = [json.loads(l) for l in open(ROOT / "dataset_with_labels" / split / "labels.jsonl") if l.strip()]
    for r in rows:
        r["wav"] = ROOT / "audio_dataset" / split / f"{r['id']}.wav"
        r["png"] = ROOT / "spectrograms" / split / f"{r['id']}.png"
    return rows


def read_audio(path):
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    x = x.mean(1)
    if sr != SR:
        from scipy.signal import resample_poly
        g = np.gcd(sr, SR)
        x = resample_poly(x, SR // g, sr // g).astype(np.float32)
    return x


def fit_length(x, n=CLIP_SAMPLES):
    x = np.asarray(x, np.float32).reshape(-1)
    return x[:n] if len(x) >= n else np.pad(x, (0, n - len(x)))


def mel_filterbank():
    """Slaney mel filterbank identical to librosa.filters.mel(sr=16000, n_fft=1024, n_mels=128, fmin=50, fmax=8000)."""
    def hz2mel(f):
        f = np.asanyarray(f, dtype=np.float64)
        mel = f / (200.0 / 3)
        lin = 1000.0 / (200.0 / 3)
        return np.where(f >= 1000.0, lin + np.log(np.maximum(f, 1e-10) / 1000.0) / (np.log(6.4) / 27.0), mel)

    def mel2hz(m):
        m = np.asanyarray(m, dtype=np.float64)
        lin = 1000.0 / (200.0 / 3)
        return np.where(m >= lin, 1000.0 * np.exp((np.log(6.4) / 27.0) * (m - lin)), (200.0 / 3) * m)

    fftfreqs = np.linspace(0, SR / 2, 1 + N_FFT // 2)
    mel_f = mel2hz(np.linspace(hz2mel(FMIN), hz2mel(FMAX), N_MELS + 2))
    fdiff = np.diff(mel_f)
    ramps = mel_f[:, None] - fftfreqs[None, :]
    lower = -ramps[:-2] / fdiff[:-1, None]
    upper = ramps[2:] / fdiff[1:, None]
    w = np.maximum(0, np.minimum(lower, upper))
    w *= (2.0 / (mel_f[2:N_MELS + 2] - mel_f[:N_MELS]))[:, None]
    return w.astype(np.float32)


_FB = mel_filterbank()


def spectrogram_u8(x, n=None):
    """16 kHz mono window -> uint8 [224,224] (dataset recipe; identical to the PNGs for 5 s input).
    n: pad/trim to n samples (default: keep the input length)."""
    from PIL import Image
    x = fit_length(x, n or len(x))
    win = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(N_FFT) / N_FFT)).astype(np.float32)
    xp = np.pad(x, (N_FFT // 2, N_FFT // 2), mode="reflect")
    nf = 1 + (len(xp) - N_FFT) // HOP
    idx = np.arange(N_FFT)[None, :] + HOP * np.arange(nf)[:, None]
    P = np.abs(np.fft.rfft(xp[idx] * win, axis=1)) ** 2
    D = 10 * np.log10(np.maximum(_FB @ P.T, 1e-10))
    D = np.maximum(D - D.max(), -TOP_DB)
    D = (D - D.min()) / (D.max() - D.min() + 1e-9) * 255
    img = Image.fromarray(D[::-1].astype(np.float32)).resize((224, 224), Image.BILINEAR)
    return np.clip(np.round(np.asarray(img)), 0, 255).astype(np.uint8)


class TorchSpectrogram:
    """Batched GPU version of spectrogram_u8 for training: [B, N_SAMPLES] -> [B,3,224,224] float in [0,1]."""

    def __init__(self, device):
        import torch
        self.torch = torch
        self.win = torch.hann_window(N_FFT, periodic=True, device=device)
        self.fb = torch.tensor(_FB, device=device)

    def __call__(self, x):
        torch = self.torch
        import torch.nn.functional as F
        S = torch.stft(x, N_FFT, HOP, window=self.win, center=True, pad_mode="reflect", return_complex=True)
        P = S.real ** 2 + S.imag ** 2                                       # [B,513,T]
        D = 10 * torch.log10(torch.clamp(self.fb @ P, min=1e-10))           # [B,128,T]
        D = D - D.amax(dim=(1, 2), keepdim=True)
        D = torch.clamp(D, min=-TOP_DB)
        mn = D.amin(dim=(1, 2), keepdim=True); mx = D.amax(dim=(1, 2), keepdim=True)
        D = (D - mn) / (mx - mn + 1e-9) * 255
        D = torch.flip(D, dims=[1]).unsqueeze(1)
        # PIL BILINEAR downscale uses an antialiased filter (support scales with ratio) -> antialias=True
        img = F.interpolate(D, size=(224, 224), mode="bilinear", align_corners=False, antialias=True)
        img = torch.round(img).clamp(0, 255) / 255.0
        return img.expand(-1, 3, -1, -1).contiguous()


def sliding_windows(x, win=N_SAMPLES, hop=int(SR * EVAL_HOP_SEC)):
    """Split a waveform into overlapping windows [K, win] (pads if shorter than one window)."""
    x = np.asarray(x, np.float32).reshape(-1)
    if len(x) <= win:
        return fit_length(x, win)[None]
    starts = list(range(0, len(x) - win + 1, hop))
    if starts[-1] != len(x) - win:
        starts.append(len(x) - win)
    return np.stack([x[s:s + win] for s in starts])


def aggregate_windows(cls_probs, wake_probs):
    """Clip-level decision from per-window outputs. Class: mean probability, except an explosion (a short
    transient) is taken from its strongest window. Wake: mean of the top-half windows (robust to a gap)."""
    cp = np.asarray(cls_probs, np.float64); wp = np.asarray(wake_probs, np.float64).reshape(-1)
    c = cp.mean(0)
    ex = CLS2IDX["explosion"]
    c[ex] = max(c[ex], cp[:, ex].max() * 0.8)
    c = c / c.sum()
    k = max(1, (len(wp) + 1) // 2)
    w = float(np.sort(wp)[-k:].mean())
    return c, w
