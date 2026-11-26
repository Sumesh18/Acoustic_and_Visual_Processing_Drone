"""audio_detector live microphone wake + classification.

Each --hop seconds the last window (model metadata window_sec, 2 s for the current model) is turned into the
dataset spectrogram and run through the ONNX model.
  gate   : windows quieter than --min-dbfs are not run (the spectrogram is min-max normalised, so near-silence
           would be stretched into fake "content" and cause false wakes); they count as idle / ambient_outdoor
  raw    : the model's decision for this window (embedded threshold)
  camera : ON when >= K of the last N raw decisions are wake AND the smoothed (EMA) wake prob is over the
           threshold, then held ON for --hold evaluations (stops flicker / single-window false wakes)
  class  : shown from EMA-smoothed class probabilities

python live_mic.py                       # default mic
python live_mic.py --list-devices
python live_mic.py --device 1 --hop 0.5 --k 2 --n 3 --hold 3 --log logs/live.jsonl
python live_mic.py --save-wake-wav logs/wake_wavs   # keep every window that woke (false-wake collection)
python live_mic.py --print-every 1        # show every evaluation (old behaviour)
python live_mic.py --file ../audio_dataset/test/c5_0022.wav
"""
import argparse
import collections
import json
import queue
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import onnxruntime as ort

from common import CLASSES, CLS2IDX, M1, SR, read_audio, spectrogram_u8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, nargs="+", default=[M1 / "out" / "echosight_m1.onnx"],
                    help="one or more ONNX models (several = probabilities averaged)")
    ap.add_argument("--device", default=None); ap.add_argument("--list-devices", action="store_true")
    ap.add_argument("--hop", type=float, default=0.5)
    ap.add_argument("--k", type=int, default=2); ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--hold", type=int, default=4)
    ap.add_argument("--ema", type=float, default=0.5, help="weight of the newest window in the smoothed probs (1 = no smoothing)")
    ap.add_argument("--min-dbfs", type=float, default=-60.0, help="skip windows quieter than this (silence gate); -200 = off")
    ap.add_argument("--threshold", type=float, default=None, help="override the embedded wake threshold")
    ap.add_argument("--duration", type=float, default=0); ap.add_argument("--file", type=Path)
    ap.add_argument("--log", type=Path)
    ap.add_argument("--save-wake-wav", type=Path, help="folder to save every 5 s window that raised a raw wake (collect false wakes)")
    ap.add_argument("--print-every", type=int, default=5,
                    help="print/log every Nth evaluation (wake/camera/class changes are always shown); 1 = every evaluation")
    a = ap.parse_args()

    if a.list_devices:
        import sounddevice as sd
        print(sd.query_devices()); return
    from predict import load_model, run_window
    sess, win_sec, thr = load_model(a.model)
    thr = a.threshold if a.threshold is not None else thr
    N_SAMPLES = int(round(win_sec * SR))
    run_window(sess, np.zeros(N_SAMPLES, np.float32))                              # warm-up
    print(f"model {' + '.join(m.name for m in a.model)} | window {win_sec:g} s | wake threshold {thr:.3f} | "
          f"gate {a.min_dbfs:g} dBFS")
    recent = collections.deque(maxlen=a.n); hold = 0; stats = collections.Counter(); last = [None]
    ema_w = [0.0]; ema_c = [np.eye(4)[CLS2IDX["ambient_outdoor"]]]
    silent_c = np.eye(4, dtype=np.float32)[CLS2IDX["ambient_outdoor"]][None]
    logf = open(a.log, "a") if a.log else None

    def handle(w):
        nonlocal hold
        t0 = time.perf_counter()
        lvl = 20 * np.log10(np.sqrt(np.mean(w ** 2)) + 1e-12)
        gated = lvl < a.min_dbfs
        if gated:
            cp, wp = silent_c, np.zeros((1, 1), np.float32)
        else:
            c_, w_ = run_window(sess, np.pad(w, (0, max(0, N_SAMPLES - len(w))))[:N_SAMPLES])
            cp, wp = c_[None], np.array([[w_]], np.float32)
        ms = (time.perf_counter() - t0) * 1000
        raw = bool(wp[0, 0] >= thr); recent.append(raw)
        ema_w[0] = a.ema * float(wp[0, 0]) + (1 - a.ema) * ema_w[0]
        ema_c[0] = a.ema * cp[0] + (1 - a.ema) * ema_c[0]
        trig = sum(recent) >= a.k and ema_w[0] >= thr
        if trig:
            hold = a.hold
        cam = hold > 0
        if not trig:
            hold = max(0, hold - 1)
        stats["n"] += 1; stats["raw_off"] += not raw; stats["cam_off"] += not cam; stats["gated"] += gated
        cls = CLASSES[int(ema_c[0].argmax())]
        if a.save_wake_wav and raw:
            import soundfile as sf
            a.save_wake_wav.mkdir(parents=True, exist_ok=True)
            sf.write(str(a.save_wake_wav / f"wake_{datetime.now():%Y%m%d_%H%M%S_%f}.wav"), np.clip(w, -1, 1), SR, subtype="PCM_16")
        changed = last[0] != (raw, cam, cls); last[0] = (raw, cam, cls)
        if not changed and (stats["n"] - 1) % max(1, a.print_every):
            return
        print(f"{datetime.now():%H:%M:%S} raw {'WAKE' if raw else 'idle'}  camera {'ON ' if cam else 'off'}  "
              f"p_drone={wp[0,0]:.2f} smooth={ema_w[0]:.2f} {'#'*int(ema_w[0]*20):<20} {cls:<18} ({ema_c[0].max():.2f})  "
              f"{lvl:6.1f} dBFS{' (quiet)' if gated else ''}  {ms:4.0f} ms",
              flush=True)
        if logf:
            logf.write(json.dumps({"t": datetime.now().isoformat(timespec="milliseconds"), "raw_wake": raw, "camera": cam,
                                   "wake_prob": round(float(wp[0, 0]), 4), "wake_smooth": round(ema_w[0], 4), "gated": gated, "sound_class": cls,
                                   "class_probs": [round(float(v), 4) for v in cp[0]], "rms_dbfs": round(float(lvl), 1)}) + "\n")
            logf.flush()

    if a.file:
        x = read_audio(a.file); h = int(a.hop * SR)
        for s in (range(0, len(x) - N_SAMPLES + 1, h) if len(x) > N_SAMPLES else [0]):
            handle(x[s:s + N_SAMPLES])
    else:
        import sounddevice as sd
        dev = int(a.device) if a.device and str(a.device).isdigit() else a.device
        try:
            sd.check_input_settings(device=dev, samplerate=SR, channels=1, dtype="float32"); sr_in = SR
        except Exception:
            sr_in = int(sd.query_devices(dev, "input")["default_samplerate"])
        q = queue.Queue()

        def cb(indata, frames, t, status):
            if status:
                print(status, file=sys.stderr)
            q.put(indata[:, 0].copy())

        ring = np.zeros(N_SAMPLES, np.float32); filled = since = 0; h = int(a.hop * SR)
        t_end = time.time() + a.duration if a.duration else float("inf")
        print(f"listening on {sd.query_devices(dev, 'input')['name']} @ {sr_in} Hz | Ctrl+C to stop (first result after {win_sec:g} s)")
        with sd.InputStream(device=dev, channels=1, samplerate=sr_in, dtype="float32", blocksize=int(sr_in * 0.1), callback=cb):
            try:
                while time.time() < t_end:
                    c = q.get()
                    if sr_in != SR:
                        from scipy.signal import resample_poly
                        g_ = np.gcd(sr_in, SR); c = resample_poly(c, SR // g_, sr_in // g_).astype(np.float32)
                    ring = np.roll(ring, -len(c)); ring[-len(c):] = c
                    filled = min(N_SAMPLES, filled + len(c)); since += len(c)
                    if filled >= N_SAMPLES and since >= h:
                        since = 0; handle(ring.copy())
                        while q.qsize() > 20:
                            q.get()
            except KeyboardInterrupt:
                pass
    if stats["n"]:
        print(f"\nwindows {stats['n']} (quiet {stats['gated']}) | optical inactivity raw {stats['raw_off']/stats['n']:.1%}, camera {stats['cam_off']/stats['n']:.1%}")


if __name__ == "__main__":
    main()
