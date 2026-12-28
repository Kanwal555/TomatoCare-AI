from pathlib import Path

import pandas as pd
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

# ---------- paths ----------
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"

# ImageNet ki mean/std (normalization ke liye standard values)
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def get_class_names():
    """10 class names alphabetical order mein (index 0 se 9 isi order se bante hain)."""
    df = pd.read_csv(DATA_DIR / "plantvillage_metadata.csv")
    return sorted(df["label"].unique())


class TomatoDataset(Dataset):
    """Ek CSV (path, label) parhta hai aur ek image + uska class index deta hai."""

    def __init__(self, csv_file, transform=None):
        self.df = pd.read_csv(csv_file)
        self.transform = transform
        self.class_names = get_class_names()
        self.class_to_idx = {name: i for i, name in enumerate(self.class_names)}

    def __len__(self):
        # DataLoader ko batao ke kitni images hain
        return len(self.df)

    def __getitem__(self, idx):
        # ek image load karo, transform lagao, (tensor, label) wapis do
        row = self.df.iloc[idx]
        image = Image.open(ROOT / row["path"]).convert("RGB")
        if self.transform:
            image = self.transform(image)
        label = self.class_to_idx[row["label"]]
        return image, label


def get_transforms(img_size=128):
    # train: resize + augmentation + tensor + normalize
    train_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    # validation/test: sirf resize + tensor + normalize (augmentation nahi)
    eval_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    return train_tf, eval_tf


def get_loaders(batch_size=32, img_size=128, num_workers=0):
    train_tf, eval_tf = get_transforms(img_size)

    train_ds = TomatoDataset(DATA_DIR / "train.csv", train_tf)
    val_ds = TomatoDataset(DATA_DIR / "validation.csv", eval_tf)
    test_ds = TomatoDataset(DATA_DIR / "test.csv", eval_tf)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    # quick test: ek batch nikal ke shapes dekho
    train_loader, val_loader, test_loader = get_loaders()
    images, labels = next(iter(train_loader))
    print("Classes:", get_class_names())
    print("Batch images:", images.shape)   # expect [32, 3, 128, 128]
    print("Batch labels:", labels.shape)   # expect [32]
    print("Train/Val/Test batches:", len(train_loader), len(val_loader), len(test_loader))
