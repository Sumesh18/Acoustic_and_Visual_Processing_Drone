"""Download a few DADS parquet shards and report label / duration composition.
python tools/probe_dads.py 4 20 37
"""
import io
import sys
from pathlib import Path

import pyarrow.parquet as pq
import soundfile as sf
from huggingface_hub import hf_hub_download

REPO = "geronimobasso/drone-audio-detection-samples"
OUT = Path(__file__).resolve().parents[1] / "data" / "external" / "dads"

for k in map(int, sys.argv[1:]):
    p = hf_hub_download(REPO, f"data/train-{k:05d}-of-00039.parquet", repo_type="dataset", local_dir=OUT)
    t = pq.read_table(p)
    labels = t.column("label").to_pylist()
    audio = t.column("audio").to_pylist()
    durs, srs = [], set()
    for a in audio[:200]:
        info = sf.info(io.BytesIO(a["bytes"]))
        durs.append(info.duration); srs.add(info.samplerate)
    print(f"shard {k}: rows {len(labels)}, drone {sum(labels)}, no-drone {len(labels)-sum(labels)}, "
          f"sr {srs}, dur(first 200) min {min(durs):.1f} median {sorted(durs)[len(durs)//2]:.1f} max {max(durs):.1f}, "
          f"cols {t.column_names}, example path {audio[0].get('path')}")
