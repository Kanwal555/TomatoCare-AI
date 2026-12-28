from pathlib import Path
import hashlib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "data" / "processed"

splits = {name: pd.read_csv(P / f"{name}.csv") for name in ["train", "validation", "test"]}

# 1) path overlap
names = list(splits)
for i in range(len(names)):
    for j in range(i + 1, len(names)):
        a, b = names[i], names[j]
        common = set(splits[a]["path"]) & set(splits[b]["path"])
        print(f"Path overlap {a} vs {b}: {len(common)}")

# 2) content (hash) overlap
hashes = {}
for name, df in splits.items():
    hashes[name] = {hashlib.md5((ROOT / p).read_bytes()).hexdigest() for p in df["path"]}
for i in range(len(names)):
    for j in range(i + 1, len(names)):
        a, b = names[i], names[j]
        print(f"Content overlap {a} vs {b}: {len(hashes[a] & hashes[b])}")

print("\nSizes:", {k: len(v) for k, v in splits.items()})
