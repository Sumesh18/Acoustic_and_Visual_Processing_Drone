"""Submission JSONL {"id","wake","sound_class"} from an ONNX model (threshold + window length inside the model).

The model's window (metadata window_sec, e.g. 2 s) is slid over each 5 s WAV with a 0.5 s hop. The per-window
outputs are aggregated per clip (common.aggregate_windows) and compared to the embedded wake threshold.
5 s models (no window_sec, or 5) get one window = identical to the dataset PNG path.

python predict.py --model out/echosight_m1.onnx --split test --out out/submission_test.jsonl
python predict.py --model out/echosight_m1.onnx --split valid --out out/pred_valid.jsonl --score
python predict.py --model out/echosight_m1_2s.onnx out/echosight_mn_2s.onnx --split test --out out/submission_test_ens.jsonl
  (several models: per-window probabilities are averaged; all must share the window length)
"""
import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from sklearn.metrics import f1_score

from common import CLASSES, M1, SR, aggregate_windows, fit_length, load_split, read_audio, sliding_windows, spectrogram_u8


class MultiModel:
    """One or more ONNX models used as one: run(None, feed) -> (class_probs, wake_prob, wake) averaged."""

    def __init__(self, sessions):
        self.sessions = sessions


def load_model(paths):
    paths = paths if isinstance(paths, (list, tuple)) else [paths]
    sess, wins, thrs = [], [], []
    for p in paths:
        s = ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])
        meta = s.get_modelmeta().custom_metadata_map
        sess.append(s); wins.append(float(meta.get("window_sec", 5.0))); thrs.append(float(meta.get("wake_threshold", 0.5)))
    if len(set(wins)) > 1:
        raise SystemExit(f"models have different windows {wins}")
    return (sess[0] if len(sess) == 1 else MultiModel(sess)), wins[0], float(np.mean(thrs))


def model_input(sess, w):
    """Feed dict for one window: raw waveform models get the samples, image models the dataset spectrogram."""
    name = sess.get_inputs()[0].name
    if name == "waveform":
        return {name: np.asarray(w, np.float32)[None]}
    g = spectrogram_u8(w).astype(np.float32) / 255.0
    return {name: np.repeat(g[None, None], 3, 1)}


def run_window(sess, w):
    """Per-window (class_probs[4], wake_prob) for one model or the average over a MultiModel."""
    ss = sess.sessions if isinstance(sess, MultiModel) else [sess]
    outs = [s.run(None, model_input(s, w)) for s in ss]
    return np.mean([o[0][0] for o in outs], 0), float(np.mean([o[1][0, 0] for o in outs]))


def predict_clip(sess, win_sec, x):
    outs = [run_window(sess, w) for w in sliding_windows(fit_length(x), int(round(win_sec * SR)))]
    return aggregate_windows([o[0] for o in outs], [o[1] for o in outs])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, nargs="+", required=True)
    ap.add_argument("--threshold", type=float, default=None, help="override the (mean) embedded wake threshold"); ap.add_argument("--split", default="test")
    ap.add_argument("--out", type=Path, required=True); ap.add_argument("--with-probs", action="store_true")
    ap.add_argument("--score", action="store_true", help="score against labels (train/valid only)")
    a = ap.parse_args()
    models = [m if m.is_absolute() else M1 / m for m in a.model]
    outp = a.out if a.out.is_absolute() else M1 / a.out
    sess, win_sec, thr = load_model(models)
    thr = a.threshold if a.threshold is not None else thr
    print(f"model {' + '.join(m.name for m in models)} | window {win_sec:g} s | wake threshold {thr:.3f}")
    rows = load_split(a.split); preds = []
    with open(outp, "w") as f:
        for r in rows:
            cp, wp = predict_clip(sess, win_sec, read_audio(r["wav"]))
            d = {"id": r["id"], "wake": bool(wp >= thr), "sound_class": CLASSES[int(cp.argmax())]}
            if a.with_probs:
                d["wake_prob"] = round(wp, 4); d["class_probs"] = [round(float(v), 4) for v in cp]
            f.write(json.dumps(d) + "\n"); preds.append(d); print(d)
    if a.score:
        yw = [r["has_drone_audio"] for r in rows]; pw = [d["wake"] for d in preds]
        acc = np.mean([r["sound_class"] == d["sound_class"] for r, d in zip(rows, preds)])
        print(json.dumps({"wake_f1": f1_score(yw, pw, zero_division=0), "class_accuracy": float(acc),
                          "optical_inactivity": float(np.mean([not w for w in pw]))}, indent=2))
    print("wrote", outp)


if __name__ == "__main__":
    main()
