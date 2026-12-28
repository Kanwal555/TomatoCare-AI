import json
import random
import shutil
from collections import Counter
from pathlib import Path

import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "PlantVillage"
META = ROOT / "data" / "processed" / "plantvillage_metadata.csv"
OUT = ROOT / "results" / "metrics" / "dataset_stats.json"
SAMPLES = ROOT / "assets" / "samples"
EXTS = {".jpg", ".jpeg", ".png"}


def main():
    formats, sizes, modes = Counter(), Counter(), Counter()
    total_files = unreadable = total_bytes = 0

    for class_dir in sorted(p for p in RAW.iterdir() if p.is_dir()):
        for f in class_dir.iterdir():
            if f.suffix.lower() not in EXTS:
                continue
            total_files += 1
            total_bytes += f.stat().st_size
            formats[f.suffix.lower()] += 1
            try:
                with Image.open(f) as im:
                    sizes[f"{im.width}x{im.height}"] += 1
                    modes[im.mode] += 1
            except Exception:
                unreadable += 1

    meta = pd.read_csv(META)
    stats = {
        "total_files": total_files,
        "valid_after_cleaning": int(len(meta)),
        "removed_in_cleaning": total_files - int(len(meta)),
        "unreadable_files": unreadable,
        "total_size_mb": round(total_bytes / 1024 / 1024, 1),
        "formats": dict(formats),
        "image_sizes": dict(sizes.most_common(5)),
        "color_modes": dict(modes),
    }
    OUT.write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))

    # 4 sample images per class (fixed seed)
    if SAMPLES.exists():
        shutil.rmtree(SAMPLES)
    rng = random.Random(42)
    for label, group in meta.groupby("label"):
        dest = SAMPLES / label
        dest.mkdir(parents=True, exist_ok=True)
        for path in rng.sample(list(group["path"]), 4):
            shutil.copy(ROOT / path, dest / Path(path).name)
    print("Samples saved in", SAMPLES)


if __name__ == "__main__":
    main()
