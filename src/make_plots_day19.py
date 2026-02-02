import os, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
import torch

from torchvision.models import resnet50, ResNet50_Weights
import torch.nn as nn
from torch.utils.data import DataLoader
from src.datasets import BrainTumorClsDataset
from src.transforms import build_transforms

# Yollar
CSV = "data/processed/meta/splits.csv"
CKPT_PATH = "outputs/cls/best.pt"
OUT_DIR = "reports/figures"
os.makedirs(OUT_DIR, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def load_model(ckpt_path):
    ckpt = torch.load(ckpt_path, map_location=DEVICE)
    class_to_idx = ckpt["class_to_idx"]
    idx_to_class = {v:k for k,v in class_to_idx.items()}

    model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
    model.fc = nn.Linear(model.fc.in_features, len(class_to_idx))
    model.load_state_dict(ckpt["model"])
    model.to(DEVICE).eval()
    return model, idx_to_class

def get_test_data():
    t_ev = build_transforms("val")
    ds_te = BrainTumorClsDataset(CSV, "test", t_ev)
    return DataLoader(ds_te, batch_size=32, shuffle=False)

@torch.no_grad()
def collect_preds(model, loader, idx_to_class):
    y_true, y_pred = [], []
    for x,y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        logits = model(x)
        preds = logits.argmax(1)
        y_true += y.cpu().tolist()
        y_pred += preds.cpu().tolist()
    return y_true, y_pred

def plot_confusion_matrix(y_true, y_pred, idx_to_class):
    cm = confusion_matrix(y_true, y_pred)
    labels = [idx_to_class[i] for i in range(len(idx_to_class))]
    plt.figure(figsize=(6,6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=labels, yticklabels=labels)
    plt.xlabel("Tahmin Edilen"); plt.ylabel("Gerçek")
    plt.title("Karışıklık Matrisi")
    out_path = os.path.join(OUT_DIR, "Sekil_7_karisiklik_matrisi.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    return out_path, cm, labels

def save_classification_report(y_true, y_pred, idx_to_class):
    labels = [idx_to_class[i] for i in range(len(idx_to_class))]
    report = classification_report(
        y_true, y_pred, target_names=labels, output_dict=True
    )
    df = pd.DataFrame(report).transpose()
    out_csv = os.path.join(OUT_DIR, "Cizelge_3_classification_report.csv")
    df.to_csv(out_csv, encoding="utf-8-sig")
    return out_csv

def main():
    model, idx_to_class = load_model(CKPT_PATH)
    loader = get_test_data()
    y_true, y_pred = collect_preds(model, loader, idx_to_class)

    p_cm, cm, labels = plot_confusion_matrix(y_true, y_pred, idx_to_class)
    p_rep = save_classification_report(y_true, y_pred, idx_to_class)

    print("Kaydedildi:")
    print("  Şekil 7 ->", p_cm)
    print("  Çizelge 3 ->", p_rep)

if __name__ == "__main__":
    main()
