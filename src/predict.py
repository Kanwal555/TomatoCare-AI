import sys
import json
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from model import TomatoCNN

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "best_model.pt"
CLASS_PATH = ROOT / "results" / "metrics" / "class_names.json"
IMG_SIZE = 128

# training jaisi hi normalization (dataset.py wali values)
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
TRANSFORM = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


def load_model():
    class_names = json.loads(CLASS_PATH.read_text())
    model = TomatoCNN(num_classes=len(class_names))
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    model.eval()  # prediction ke waqt dropout band
    return model, class_names


def predict_image(image, model, class_names, top_k=3):
    """image: PIL image. Return: [(class_name, probability), ...] top_k tak."""
    x = TRANSFORM(image.convert("RGB")).unsqueeze(0)   # [1, 3, 128, 128]
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0]      # logits -> probabilities
    top = torch.topk(probs, top_k)
    return [(class_names[i].replace("Tomato___", ""), float(p)) for p, i in zip(top.values, top.indices)]


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python src/predict.py <image_path>")
        sys.exit(1)
    model, class_names = load_model()
    for name, prob in predict_image(Image.open(sys.argv[1]), model, class_names):
        print(f"{name:<45} {prob*100:.2f}%")
