"""Score ONNX model sets on the held-out external windows (data/holdout_ext, built by tools/build_holdout.py).

python tools/score_holdout.py --set pair=out/a.onnx,out/b.onnx --set ho=out/c.onnx [--per-source 300]
Each 5 s window is scored exactly like a field clip (sliding 2 s windows, clip aggregation), wake threshold 0.65.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import CLASSES, DATA  # noqa: E402
from predict import load_model, predict_clip  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", action="append", required=True); ap.add_argument("--per-source", type=int, default=300)
    ap.add_argument("--threshold", type=float, default=0.65)
    a = ap.parse_args()
    d = DATA / "holdout_ext"
    X = np.load(d / "X.npy", mmap_mode="r"); C, W, S = np.load(d / "cls.npy"), np.load(d / "wake.npy"), np.load(d / "src.npy")
    rng = np.random.default_rng(0)
    idx = np.concatenate([rng.permutation(np.flatnonzero(S == s))[:a.per_source] for s in sorted(set(S))])
    print("windows per source:", {s: int((S[idx] == s).sum()) for s in sorted(set(S))})
    for spec in a.set:
        name, paths = spec.split("=")
        sess, win, _ = load_model(paths.split(","))
        P, Q = [], []
        for i in idx:
            cp, wp = predict_clip(sess, win, X[i].astype(np.float32) / 32767)
            P.append(int(np.argmax(cp))); Q.append(wp)
        P, Q = np.array(P), np.array(Q) >= a.threshold
        c, w, s = C[idx], W[idx], S[idx]
        print(f"\n== {name}")
        for src in sorted(set(s)):
            m = s == src
            acc = f"class acc {np.mean(P[m] == c[m]):.3f}" if c[m][0] >= 0 else "class n/a      "
            wk = f"wake recall {Q[m].mean():.3f}" if w[m][0] else f"false wake {Q[m].mean():.3f}"
            print(f"  {src:28s} n={m.sum():4d}  {acc}  {wk}")
        lab = c >= 0
        per = [np.mean(P[lab & (c == k)] == k) for k in range(4)]
        tp, fp, fn = (Q & (w == 1)).sum(), (Q & (w == 0)).sum(), (~Q & (w == 1)).sum()
        print(f"  ALL: class acc {np.mean(P[lab] == c[lab]):.3f}  balanced {np.mean(per):.3f} "
              f"[{' '.join(f'{x:.2f}' for x in per)}]  wake F1 {2 * tp / (2 * tp + fp + fn):.3f}  "
              f"recall {tp / (tp + fn):.3f}  false-wake rate {fp / (w == 0).sum():.3f}", flush=True)


if __name__ == "__main__":
    main()
