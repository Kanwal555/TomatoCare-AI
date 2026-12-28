import json

import matplotlib.pyplot as plt
import mlflow
import torch
from sklearn.metrics import (ConfusionMatrixDisplay, classification_report,
                             confusion_matrix, f1_score)

from dataset import get_class_names, get_loaders
from model import TomatoCNN
from train import DEVICE, METRIC_DIR, MODELS_DIR, PLOT_DIR


def main():
    class_names = get_class_names()
    short = [c.replace("Tomato___", "") for c in class_names]

    _, _, test_loader = get_loaders(batch_size=64, img_size=128)

    model = TomatoCNN(num_classes=10).to(DEVICE)
    model.load_state_dict(torch.load(MODELS_DIR / "best_model.pt", map_location=DEVICE))
    model.eval()

    y_true, y_pred = [], []
    with torch.no_grad():
        for images, labels in test_loader:
            outputs = model(images.to(DEVICE))
            y_pred += outputs.argmax(1).cpu().tolist()
            y_true += labels.tolist()

    acc = sum(int(a == b) for a, b in zip(y_true, y_pred)) / len(y_true)
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    print(f"Test accuracy: {acc:.4f} | Macro F1: {macro_f1:.4f}")
    print(classification_report(y_true, y_pred, target_names=short, digits=4))

    # confusion matrix plot
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(10, 9))
    ConfusionMatrixDisplay(cm, display_labels=short).plot(ax=ax, xticks_rotation=90, colorbar=False)
    plt.tight_layout()
    cm_path = PLOT_DIR / "confusion_matrix.png"
    plt.savefig(cm_path, dpi=150)
    plt.close()

    # metrics save
    report = classification_report(y_true, y_pred, target_names=short, output_dict=True)
    metrics_path = METRIC_DIR / "test_metrics.json"
    metrics_path.write_text(json.dumps({"test_acc": acc, "macro_f1": macro_f1, "report": report}, indent=2))

    # MLflow mein bhi log
    with mlflow.start_run(run_name="test_evaluation"):
        mlflow.log_metrics({"test_acc": acc, "test_macro_f1": macro_f1})
        mlflow.log_artifact(str(cm_path), "plots")
        mlflow.log_artifact(str(metrics_path), "metrics")


if __name__ == "__main__":
    main()