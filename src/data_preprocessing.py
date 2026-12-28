from pathlib import Path
import hashlib

import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.model_selection import train_test_split

# ---------- paths ----------
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw" / "PlantVillage"
OUT_DIR = ROOT / "data" / "processed"
PLOT_DIR = ROOT / "results" / "plots"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)

EXTS = {".jpg", ".jpeg", ".png"}


def build_metadata():
    """EXTRACT + TRANSFORM: har image check karo, corrupt aur duplicate nikal do."""
    rows, corrupt, dupes, seen = [], 0, 0, set()

    for class_dir in sorted(p for p in RAW_DIR.iterdir() if p.is_dir()):
        for img in sorted(class_dir.iterdir()):
            if img.suffix.lower() not in EXTS:
                continue

            # 1) corrupt check
            try:
                with Image.open(img) as im:
                    im.verify()
            except Exception:
                corrupt += 1
                continue

            # 2) exact duplicate check (same file content = same hash)
            h = hashlib.md5(img.read_bytes()).hexdigest()
            if h in seen:
                dupes += 1
                continue
            seen.add(h)

            # path project root se relative, taake kisi bhi machine pe chale
            rows.append({"path": str(img.relative_to(ROOT)), "label": class_dir.name})

    print(f"Valid: {len(rows)} | Corrupt skipped: {corrupt} | Duplicates skipped: {dupes}")
    return pd.DataFrame(rows)


def main():
    df = build_metadata()

    # LOAD: metadata save
    df.to_csv(OUT_DIR / "plantvillage_metadata.csv", index=False)

    # class counts + plot
    counts = df["label"].value_counts().sort_values()
    print("\nImages per class:\n", counts)
    counts.plot(kind="barh", figsize=(9, 5), title="Images per class (after cleaning)")
    plt.xlabel("Number of images")
    plt.tight_layout()
    plt.savefig(PLOT_DIR / "class_distribution.png", dpi=150)
    plt.close()

    # stratified split 70 / 15 / 15
    train, temp = train_test_split(
        df, test_size=0.30, stratify=df["label"], random_state=42
    )
    val, test = train_test_split(
        temp, test_size=0.50, stratify=temp["label"], random_state=42
    )

    # LOAD: split CSVs save
    train.to_csv(OUT_DIR / "train.csv", index=False)
    val.to_csv(OUT_DIR / "validation.csv", index=False)
    test.to_csv(OUT_DIR / "test.csv", index=False)

    print(f"\nTrain: {len(train)} | Validation: {len(val)} | Test: {len(test)}")
    print(f"Saved in: {OUT_DIR}")


if __name__ == "__main__":
    main()
