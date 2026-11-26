"""Leak-free external test set: hold out whole sources, rebuild the training pools without them.

Held out (never used for training):  DADS shards 35-38 (drone + no-drone), FSD50K official eval split, ESC-50 fold 5.
Writes  data/pools_ho/   training pools (drone, nodrone, ext_all_shuf[_y]) from everything else
        data/holdout_ext/  X.npy int16 [N, 5 s], cls.npy (0-3, -1 = no-drone without class), wake.npy, src.npy
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import CLS2IDX, DATA  # noqa: E402
from prepare_external import ESC_MAP, dads, esc50, fsd50k, to_int16  # noqa: E402

HO_SHARDS = {35, 36, 37, 38}


def main():
    rng = np.random.default_rng(0)
    shards = sorted((DATA / "external" / "dads").rglob("*.parquet"))
    tr_sh = [p for i, p in enumerate(shards) if i not in HO_SHARDS]
    ho_sh = [p for i, p in enumerate(shards) if i in HO_SHARDS]
    tr_dir, ho_dir = DATA / "pools_ho", DATA / "holdout_ext"
    tr_dir.mkdir(exist_ok=True); ho_dir.mkdir(exist_ok=True)
    X, C, W, S = [], [], [], []

    def add(ws, cls, wake, src):
        X.extend(ws); C.extend([cls] * len(ws)); W.extend([wake] * len(ws)); S.extend([src] * len(ws))

    # held-out DADS first (small), then training DADS
    d, n = dads(rng, 1500, 1500, ho_sh)
    add(d, 0, 1, "dads_drone"); add(n, -1, 0, "dads_nodrone")
    d, n = dads(rng, 15000, 8000, tr_sh)
    np.save(tr_dir / "drone.npy", np.stack(d)); np.save(tr_dir / "nodrone.npy", np.stack(n[:3000]))
    print("train drone", len(d), "nodrone", min(3000, len(n)), flush=True); del d, n

    ho_esc = esc50(rng, keep=lambda r: r["fold"] == "5"); tr_esc = esc50(rng, keep=lambda r: r["fold"] != "5")
    ho_fsd = fsd50k(rng, 1, keep=lambda r: r["split"] == "eval")
    tr_fsd = fsd50k(rng, 3, keep=lambda r: r["split"] == "dev")
    xs, ys = [], []
    for c in ESC_MAP:
        for name, ws in (("esc", ho_esc[c]), ("fsd", ho_fsd[c])):
            ws = [to_int16(w) for w in ws]
            if len(ws) > 1500:
                ws = [ws[i] for i in rng.choice(len(ws), 1500, replace=False)]
            add(ws, CLS2IDX[c], 0, f"{name}_{c}")
        ws = tr_esc[c] + tr_fsd[c]
        if len(ws) > 8000:
            ws = [ws[i] for i in rng.choice(len(ws), 8000, replace=False)]
        xs.append(to_int16(np.stack(ws))); ys += [CLS2IDX[c]] * len(ws)
        print("train", c, len(ws), flush=True)
    xa, ya = np.concatenate(xs), np.array(ys, np.int64); del xs
    perm = rng.permutation(len(ya))
    np.save(tr_dir / "ext_all_shuf.npy", xa[perm]); np.save(tr_dir / "ext_all_shuf_y.npy", ya[perm]); del xa

    np.save(ho_dir / "X.npy", np.stack(X)); np.save(ho_dir / "cls.npy", np.array(C))
    np.save(ho_dir / "wake.npy", np.array(W)); np.save(ho_dir / "src.npy", np.array(S))
    from collections import Counter
    print("holdout", Counter(S))


if __name__ == "__main__":
    main()
