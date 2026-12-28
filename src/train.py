import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import mlflow
import mlflow.pytorch
import pandas as pd
import torch
import torch.nn as nn
from mlflow.models import infer_signature

from dataset import DATA_DIR, get_class_names, get_loaders
from model import TomatoCNN

# ---------- paths ----------
ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
PLOT_DIR = ROOT / "results" / "plots"
METRIC_DIR = ROOT / "results" / "metrics"
for d in (MODELS_DIR, PLOT_DIR, METRIC_DIR):
    d.mkdir(parents=True, exist_ok=True)

# ---------- MLflow setup ----------
# runs/metrics/params: mlflow.db (SQLite) mein, artifacts (model, plots): mlruns/ folder mein
mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
EXPERIMENT_NAME = "tomato-disease-cnn"
if mlflow.get_experiment_by_name(EXPERIMENT_NAME) is None:
    mlflow.create_experiment(EXPERIMENT_NAME, artifact_location=(ROOT / "mlruns").as_uri())
mlflow.set_experiment(EXPERIMENT_NAME)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_class_weights():
    """Chhoti class ko bara weight, taake imbalance ka asar kam ho (sirf train data se)."""
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    class_names = get_class_names()
    counts = train_df["label"].value_counts().reindex(class_names)
    weights = len(train_df) / (len(class_names) * counts)
    return torch.tensor(weights.values, dtype=torch.float32)


def train_one_epoch(model, loader, criterion, optimizer):
    model.train()  # dropout/batchnorm training mode mein
    total_loss, correct, total = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        optimizer.zero_grad()              # 1) purane gradients saaf
        outputs = model(images)            # 2) forward pass
        loss = criterion(outputs, labels)  # 3) loss nikalo
        loss.backward()                    # 4) gradients nikalo (backpropagation)
        optimizer.step()                   # 5) weights update

        total_loss += loss.item() * images.size(0)
        correct += (outputs.argmax(1) == labels).sum().item()
        total += images.size(0)
    return total_loss / total, correct / total


def evaluate(model, loader, criterion):
    model.eval()  # dropout band, batchnorm fixed stats
    total_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():  # gradients nahi chahiye: memory aur time bachta hai
        for images, labels in loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item() * images.size(0)
            correct += (outputs.argmax(1) == labels).sum().item()
            total += images.size(0)
    return total_loss / total, correct / total


def plot_history(history, save_path):
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(epochs, history["train_loss"], label="train")
    ax[0].plot(epochs, history["val_loss"], label="validation")
    ax[0].set_title("Loss"); ax[0].set_xlabel("Epoch"); ax[0].legend()
    ax[1].plot(epochs, history["train_acc"], label="train")
    ax[1].plot(epochs, history["val_acc"], label="validation")
    ax[1].set_title("Accuracy"); ax[1].set_xlabel("Epoch"); ax[1].legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def train_model(params, run_name=None, nested=False, final=True, epoch_callback=None):
    """
    params: dict (lr, batch_size, dropout, weight_decay, epochs, img_size, optimizer)
    final=True  -> plots, history aur model save/log karta hai (tune.py trials mein False)
    Return: best validation accuracy aur best validation loss
    """
    torch.manual_seed(42)
    train_loader, val_loader, _ = get_loaders(params["batch_size"], params["img_size"])

    model = TomatoCNN(num_classes=10, dropout=params["dropout"]).to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=get_class_weights().to(DEVICE))

    if params["optimizer"] == "adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=params["lr"], weight_decay=params["weight_decay"])
    else:
        optimizer = torch.optim.SGD(model.parameters(), lr=params["lr"], momentum=0.9, weight_decay=params["weight_decay"])

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_loss, best_val_acc, best_epoch, best_state = float("inf"), 0.0, 0, None

    with mlflow.start_run(run_name=run_name, nested=nested):
        # ---- parameters log ----
        mlflow.log_params({**params, "device": str(DEVICE), "num_params": sum(p.numel() for p in model.parameters())})

        for epoch in range(1, params["epochs"] + 1):
            tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer)
            va_loss, va_acc = evaluate(model, val_loader, criterion)

            for k, v in zip(history, (tr_loss, va_loss, tr_acc, va_acc)):
                history[k].append(v)

            # ---- metrics per epoch log ----
            mlflow.log_metrics(
                {"train_loss": tr_loss, "val_loss": va_loss, "train_acc": tr_acc, "val_acc": va_acc},
                step=epoch,
            )
            print(f"Epoch {epoch:02d}/{params['epochs']} | train loss {tr_loss:.4f} acc {tr_acc:.4f} "
                  f"| val loss {va_loss:.4f} acc {va_acc:.4f}")

            # best model = sab se kam validation loss
            if va_loss < best_val_loss:
                best_val_loss, best_val_acc, best_epoch = va_loss, va_acc, epoch
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

            if epoch_callback is not None:  # tune.py ke liye (pruning)
                epoch_callback(epoch, va_acc)

        mlflow.log_metrics({"best_val_loss": best_val_loss, "best_val_acc": best_val_acc, "best_epoch": best_epoch})

        if final:
            model.load_state_dict(best_state)
            model.cpu().eval()

            # ---- artifacts: plot, history, class names ----
            plot_path = PLOT_DIR / "loss_curves.png"
            plot_history(history, plot_path)
            pd.DataFrame(history).to_csv(METRIC_DIR / "history.csv", index_label="epoch0")
            class_path = METRIC_DIR / "class_names.json"
            class_path.write_text(json.dumps(get_class_names(), indent=2))
            mlflow.log_artifact(str(plot_path), "plots")
            mlflow.log_artifact(str(METRIC_DIR / "history.csv"), "metrics")
            mlflow.log_artifact(str(class_path), "metrics")

            # ---- model: local file + MLflow ----
            torch.save(best_state, MODELS_DIR / "best_model.pt")
            sample = torch.randn(1, 3, params["img_size"], params["img_size"])
            with torch.no_grad():
                sample_out = model(sample).numpy()
            signature = infer_signature(sample.numpy(), sample_out)
            mlflow.pytorch.log_model(
                model,
                name="model",
                signature=signature,
                input_example=sample.numpy(),
                serialization_format="pickle",
            )
            print(f"\nBest epoch: {best_epoch} | best val loss {best_val_loss:.4f} | best val acc {best_val_acc:.4f}")
            print("Model saved: models/best_model.pt + MLflow run")

    return best_val_acc, best_val_loss


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--img_size", type=int, default=128)
    p.add_argument("--optimizer", choices=["adam", "sgd"], default="adam")
    p.add_argument("--run_name", type=str, default="baseline")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    print("Device:", DEVICE)
    params = {
        "epochs": args.epochs, "lr": args.lr, "batch_size": args.batch_size,
        "dropout": args.dropout, "weight_decay": args.weight_decay,
        "img_size": args.img_size, "optimizer": args.optimizer,
    }
    train_model(params, run_name=args.run_name)