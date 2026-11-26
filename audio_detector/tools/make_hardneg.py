"""Build data/pools/hardneg.npy from recordings of sounds that must NOT wake the camera (laptop fan, AC, hum...).

Put any WAV/FLAC/OGG files (any length, any sample rate) in data/hard_negatives/ (subfolders ok), then:
  python tools/make_hardneg.py
  python tools/make_hardneg.py --src logs/wake_wavs      # e.g. false wakes saved by live_mic.py --save-wake-wav
Files are cut into 5 s windows with a 2.5 s hop; near-silent windows are dropped. train.py picks the pool up automatically
and trains these windows as wake=0, class ambient_outdoor.

--augment K adds K augmented copies of every window (default 8), so a short recording becomes a varied pool:
  speed/pitch shift +-12% (fan RPM changes), random EQ tilt / low-pass (different mics & placement),
  gain -15..+10 dB with soft clipping (mic closer / louder), added mic noise, random time shift.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import DATA, CLIP_SAMPLES as N_SAMPLES, read_audio, fit_length  # noqa: E402


def augment(w, rng):
    from scipy.signal import resample, lfilter, butter
    n = len(w)
    r = rng.uniform(0.88, 1.12)                                    # speed/pitch (fan RPM)
    y = resample(np.tile(w, 2), int(2 * n / r))
    st = rng.integers(0, max(1, len(y) - n)); y = fit_length(y[st:st + n])
    if rng.random() < 0.5:                                         # spectral tilt via 1st-order pre/de-emphasis
        c = rng.uniform(-0.7, 0.7); y = lfilter([1, -c], [1], y) if c > 0 else lfilter([1], [1, c], y)
    if rng.random() < 0.3:                                         # low-pass (muffled / further away)
        b, a_ = butter(2, rng.uniform(2000, 7000) / 8000); y = lfilter(b, a_, y)
    rms = np.sqrt(np.mean(y ** 2)) + 1e-9
    y = y / rms * 10 ** (rng.uniform(-40, -12) / 20)               # level -40..-12 dBFS
    if rng.random() < 0.3:
        y = np.tanh(y * rng.uniform(2, 6)) / np.tanh(rng.uniform(2, 6))   # soft clipping (mic right at the vent)
    y = y + rng.standard_normal(n) * 10 ** (rng.uniform(-70, -45) / 20)  # mic self-noise
    return np.roll(y, rng.integers(0, n)).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, nargs="+", default=[DATA / "hard_negatives"])
    ap.add_argument("--out", type=Path, default=DATA / "pools" / "hardneg.npy")
    ap.add_argument("--augment", type=int, default=8, help="augmented copies per window (0 = none)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-dbfs", type=float, default=-70, help="drop windows quieter than this")
    a = ap.parse_args()
    files = sorted(f for s in a.src for f in (s.rglob("*") if s.is_dir() else [s]) if f.suffix.lower() in {".wav", ".flac", ".ogg"})
    if not files:
        sys.exit(f"no audio files found in {[str(s) for s in a.src]}")
    win, hop = [], N_SAMPLES // 2
    for f in files:
        x = read_audio(f)
        starts = range(0, len(x) - N_SAMPLES + 1, hop) if len(x) >= N_SAMPLES else [0]
        n0 = len(win)
        for s in starts:
            w = fit_length(x[s:s + N_SAMPLES])
            if 20 * np.log10(np.sqrt(np.mean(w ** 2)) + 1e-12) >= a.min_dbfs:
                win.append((np.clip(w, -1, 1) * 32767).astype(np.int16))
        print(f"{f.name}: {len(win) - n0} windows")
    if a.augment:
        rng = np.random.default_rng(a.seed); base = [w.astype(np.float32) / 32767 for w in win]
        for w in base:
            for _ in range(a.augment):
                win.append((np.clip(augment(w, rng), -1, 1) * 32767).astype(np.int16))
        print(f"augmented: {len(base)} originals x {a.augment} -> {len(win)} windows total")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.save(a.out, np.stack(win))
    print(f"saved {len(win)} windows -> {a.out}")


if __name__ == "__main__":
    main()
