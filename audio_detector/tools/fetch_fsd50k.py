"""Select FSD50K clips for our 3 non-drone classes and download only those WAVs (HF mirror Fhrozen/FSD50k).

A clip is kept only if its labels map to exactly ONE of our classes and it has no excluded label
(music, thunder, which sounds like a blast). Writes data/external/fsd50k/selection.csv (fname,split,cls).

python tools/fetch_fsd50k.py            # select + download
python tools/fetch_fsd50k.py --dry-run  # counts only
"""
import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import DATA  # noqa: E402

REPO = "Fhrozen/FSD50k"
OUT = DATA / "external" / "fsd50k"
MAP = {
    "explosion": ["Explosion", "Gunshot_and_gunfire", "Fireworks", "Boom"],
    "vehicle_mechanical": ["Motor_vehicle_(road)", "Car", "Truck", "Bus", "Motorcycle", "Engine", "Idling",
                           "Accelerating_and_revving_and_vroom", "Engine_starting", "Car_passing_by", "Rail_transport",
                           "Train", "Aircraft", "Fixed-wing_aircraft_and_airplane", "Power_tool", "Drill", "Tools",
                           "Traffic_noise_and_roadway_noise", "Mechanical_fan", "Race_car_and_auto_racing"],
    "ambient_outdoor": ["Wind", "Rain", "Raindrop", "Stream", "Ocean", "Bird",
                        "Bird_vocalization_and_bird_call_and_bird_song", "Insect", "Rustling_leaves"],
}
EXCLUDE = {"Music", "Thunder", "Thunderstorm", "Musical_instrument", "Wind_instrument_and_woodwind_instrument",
           "Wind_chime", "Singing"}


def select():
    from huggingface_hub import hf_hub_download
    inv = {lab: c for c, labs in MAP.items() for lab in labs}
    rows = []
    for split in ("dev", "eval"):
        p = OUT / "labels" / f"{split}.csv"
        if not p.exists():
            hf_hub_download(REPO, f"labels/{split}.csv", repo_type="dataset", local_dir=OUT)
        for r in csv.DictReader(open(p)):
            labs = set(r["labels"].split(","))
            if labs & EXCLUDE:
                continue
            cls = {inv[l] for l in labs if l in inv}
            if len(cls) == 1:
                rows.append((r["fname"], split, cls.pop()))
    return rows


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    rows = select()
    from collections import Counter
    print(Counter(c for _, _, c in rows))
    with open(OUT / "selection.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["fname", "split", "cls"]); w.writerows(rows)
    if a.dry_run:
        return
    from huggingface_hub import snapshot_download
    pats = [f"clips/{s}/{n}.wav" for n, s, _ in rows]
    for i in range(0, len(pats), 1000):                      # chunks keep each request list manageable
        snapshot_download(REPO, repo_type="dataset", local_dir=OUT, allow_patterns=pats[i:i + 1000], max_workers=8)
        print(f"downloaded {min(i + 1000, len(pats))}/{len(pats)}", flush=True)


if __name__ == "__main__":
    main()
