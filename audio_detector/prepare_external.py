"""Build 5 s / 16 kHz training pools from public data into data/pools/*.npy (int16 [N, 80000]).

  drone.npy      DADS drone clips (consecutive clips joined into streams, cut into 5 s windows)  -> drone_buzz, wake=1
  nodrone.npy    DADS no-drone clips (UrbanSound8K / TUT / ESC / DNC mix, no class label)       -> wake=0, class unknown
  esc_<cls>.npy  ESC-50 categories mapped to our 4 classes                                       -> labelled, wake=0

  ext_all.npy    ESC-50 + FSD50K clips for our 3 non-drone classes, labels in ext_all_y.npy       -> labelled, wake=0

python prepare_external.py --max-drone 15000 --max-nodrone 8000
Short stationary clips are looped to fill 5 s (zero padding would let a 2 s training crop be pure silence with a
class label); explosion clips get one window with the blast placed at a random time.
"""
import argparse
import csv
import io
import json
import re
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

from common import DATA, CLIP_SAMPLES as N_SAMPLES, SR, read_audio

ESC_MAP = {
    "vehicle_mechanical": ["engine", "train", "airplane", "helicopter", "chainsaw", "hand_saw", "vacuum_cleaner",
                           "siren", "car_horn"],
    "explosion": ["fireworks"],
    "ambient_outdoor": ["wind", "rain", "chirping_birds", "crickets", "insects", "sea_waves", "frog", "crow"],
}


def to_int16(x):
    return (np.clip(x, -1, 1) * 32767).astype(np.int16)


def windows_from_stream(x, hop=N_SAMPLES):
    return [x[s:s + N_SAMPLES] for s in range(0, len(x) - N_SAMPLES + 1, hop)]


def not_silent(w, thr_db=-60):
    return 20 * np.log10(np.sqrt(np.mean(w.astype(np.float32) ** 2)) + 1e-9) > thr_db


def dads(rng, max_drone, max_nodrone, shards=None):
    shards = shards or sorted((DATA / "external" / "dads").rglob("*.parquet"))
    drone_w, nod_w = [], []
    for p in shards:
        t = pq.read_table(p)
        items = []
        for a, lab in zip(t.column("audio").to_pylist(), t.column("label").to_pylist()):
            m = re.search(r"(\d+)", a.get("path") or "")
            x, sr = sf.read(io.BytesIO(a["bytes"]), dtype="float32", always_2d=True)
            x = x.mean(1)
            if sr != SR:
                continue
            items.append((lab, int(m.group(1)) if m else 0, x))
        for lab in (0, 1):
            seq = sorted([it for it in items if it[0] == lab], key=lambda it: it[1])
            long_ = [it[2] for it in seq if len(it[2]) >= N_SAMPLES]
            short = [it[2] for it in seq if len(it[2]) < N_SAMPLES]
            ws = []
            for x in long_:                                  # long recordings: 5 s windows, 2.5 s hop
                ws += windows_from_stream(x, N_SAMPLES // 2)
            if short:                                         # short clips: join consecutive ids into a stream
                ws += windows_from_stream(np.concatenate(short))
            ws = [w for w in ws if not_silent(w)]
            cap = int(np.ceil((max_drone if lab == 1 else max_nodrone) / len(shards) * 1.3))   # per-shard share
            if len(ws) > cap:
                ws = [ws[i] for i in rng.choice(len(ws), cap, replace=False)]
            (drone_w if lab == 1 else nod_w).extend(to_int16(w) for w in ws)
        del items, t
        print(f"{p.name}: total drone windows {len(drone_w)}, no-drone windows {len(nod_w)}", flush=True)
    rng.shuffle(drone_w); rng.shuffle(nod_w)
    return drone_w[:max_drone], nod_w[:max_nodrone]


def trim(x, thr=1e-4):
    nz = np.flatnonzero(np.abs(x) > thr)
    return x[nz[0]:nz[-1] + 1] if len(nz) else x[:0]


def fill_windows(x, cls, rng, max_win=3):
    """Clip -> list of 5 s windows. Explosion: one window, loudest 25 ms frame at 0.5..4.5 s, zero padded.
    Other classes: up to max_win windows (5 s hop, random offset); clips shorter than 5 s are looped."""
    x = trim(x)
    if len(x) < SR // 4:
        return []
    if cls == "explosion":
        fr = 400
        e = np.convolve(x ** 2, np.ones(fr) / fr, mode="same")
        pk = int(e.argmax()); pos = int(rng.uniform(0.5, 4.5) * SR)
        w = np.zeros(N_SAMPLES, np.float32)
        s0 = pk - pos                                   # source index that lands at w[0]
        a, b = max(0, s0), min(len(x), s0 + N_SAMPLES)
        w[a - s0:b - s0] = x[a:b]
        return [w]
    if len(x) < N_SAMPLES:
        x = np.tile(x, int(np.ceil(N_SAMPLES / len(x))) + 1)
        st = int(rng.integers(0, len(x) - N_SAMPLES + 1))
        return [x[st:st + N_SAMPLES]]
    off = int(rng.integers(0, (len(x) - N_SAMPLES) % N_SAMPLES + 1))
    ws = windows_from_stream(x[off:])
    if len(ws) > max_win:
        ws = [ws[i] for i in sorted(rng.choice(len(ws), max_win, replace=False))]
    return ws


def fsd50k(rng, max_win, keep=lambda r: True):
    base = DATA / "external" / "fsd50k"
    out = {c: [] for c in ESC_MAP}
    rows = list(csv.DictReader(open(base / "selection.csv")))
    rows = [r for r in rows if keep(r)]
    for i, r in enumerate(rows):
        p = base / "clips" / r["split"] / f"{r['fname']}.wav"
        if not p.exists():
            continue
        try:
            x = read_audio(p)
        except Exception:
            continue
        out[r["cls"]] += [w for w in fill_windows(x, r["cls"], rng, max_win) if not_silent(w)]
        if i % 1000 == 0:
            print(f"fsd50k {i}/{len(rows)}: " + ", ".join(f"{c} {len(v)}" for c, v in out.items()), flush=True)
    return out


def esc50(rng=None, keep=lambda r: True):
    base = DATA / "external" / "ESC-50-master"
    out = {c: [] for c in ESC_MAP}
    inv = {cat: c for c, cats in ESC_MAP.items() for cat in cats}
    for row in csv.DictReader(open(base / "meta" / "esc50.csv")):
        c = inv.get(row["category"])
        if c and keep(row):
            x = read_audio(base / "audio" / row["filename"])
            out[c] += [w for w in fill_windows(x, c, rng, 1) if not_silent(w)]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-drone", type=int, default=6000)
    ap.add_argument("--max-nodrone", type=int, default=3000)
    ap.add_argument("--max-per-class", type=int, default=8000, help="cap on ESC+FSD windows per class")
    ap.add_argument("--fsd-windows", type=int, default=3, help="max 5 s windows taken from one long FSD50K clip")
    ap.add_argument("--out", default=None, help="pool folder (default data/pools)")
    ap.add_argument("--skip-dads", action="store_true", help="keep existing drone/nodrone pools")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    pools = Path(a.out) if a.out else DATA / "pools"; pools.mkdir(parents=True, exist_ok=True)
    stats = {}
    if not a.skip_dads:
        d, n = dads(rng, a.max_drone, a.max_nodrone)
        for name, ws in [("drone", d), ("nodrone", n)]:
            np.save(pools / f"{name}.npy", np.stack(ws)); stats[name] = len(ws)
            del ws
        del d, n
    esc = esc50(rng)
    for c, ws in esc.items():
        np.save(pools / f"esc_{c}.npy", to_int16(np.stack(ws))); stats[f"esc_{c}"] = len(ws)
    fsd = fsd50k(rng, a.fsd_windows) if (DATA / "external" / "fsd50k" / "selection.csv").exists() else {c: [] for c in ESC_MAP}
    from common import CLS2IDX
    xs, ys = [], []
    for c in ESC_MAP:
        ws = esc[c] + fsd[c]
        if len(ws) > a.max_per_class:
            ws = [ws[i] for i in rng.choice(len(ws), a.max_per_class, replace=False)]
        stats[f"ext_{c}"] = len(ws); stats[f"fsd_{c}"] = len(fsd[c])
        xs.append(to_int16(np.stack(ws))); ys += [CLS2IDX[c]] * len(ws)
    np.save(pools / "ext_all.npy", np.concatenate(xs)); np.save(pools / "ext_all_y.npy", np.array(ys, np.int64))
    json.dump(stats, open(pools / "stats.json", "w"), indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
