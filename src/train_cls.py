# src/train_cls.py
import os, json, math, time
import pandas as pd
import torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision.models import resnet50, ResNet50_Weights
from sklearn.metrics import accuracy_score, f1_score
from src.datasets import BrainTumorClsDataset
from src.transforms import build_transforms

CSV = "data/processed/meta/splits.csv"
OUT = "outputs/cls"
BATCH = 32
EPOCHS = 20
LR = 1e-4
WD = 1e-4
NUM_WORKERS = 2
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

os.makedirs(OUT, exist_ok=True)

def make_loaders():
    t_tr = build_transforms("train")
    t_ev = build_transforms("val")
    ds_tr = BrainTumorClsDataset(CSV, "train", t_tr)
    ds_va = BrainTumorClsDataset(CSV, "val", t_ev, class_to_idx=ds_tr.class_to_idx)
    ds_te = BrainTumorClsDataset(CSV, "test", t_ev, class_to_idx=ds_tr.class_to_idx)

    # class weights → balanced sampling
    y = pd.read_csv(CSV); y = y[y.split=="train"]["label"]
    cls_to_idx = ds_tr.class_to_idx
    counts = y.value_counts().reindex(sorted(cls_to_idx.keys())).fillna(0).values
    class_weights = torch.tensor(1.0/(counts+1e-6), dtype=torch.float)
    sample_weights = [class_weights[cls_to_idx[l]] for l in pd.read_csv(CSV)[lambda d: d.split=="train"]["label"]]
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)

    dl_tr = DataLoader(ds_tr, batch_size=BATCH, sampler=sampler, num_workers=NUM_WORKERS, pin_memory=True)
    dl_va = DataLoader(ds_va, batch_size=BATCH, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
    dl_te = DataLoader(ds_te, batch_size=BATCH, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
    return dl_tr, dl_va, dl_te, len(cls_to_idx), cls_to_idx

def build_model(num_classes):
    m = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
    m.fc = nn.Linear(m.fc.in_features, num_classes)
    return m

@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    all_pred, all_true = [], []
    for x, y in loader:
        x = x.to(device)
        # y zaten Tensor ise .to(device), değilse torch.as_tensor
        y = y.to(device) if hasattr(y, "to") else torch.as_tensor(y, device=device)
        logits = model(x)
        pred = logits.argmax(1)
        all_pred += pred.cpu().tolist()
        all_true += y.cpu().tolist()
    acc = accuracy_score(all_true, all_pred)
    f1  = f1_score(all_true, all_pred, average="macro")
    return acc, f1

def main():
    dl_tr, dl_va, dl_te, n_cls, class_to_idx = make_loaders()
    model = build_model(n_cls).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    best_f1, best_path = -1, os.path.join(OUT, "best.pt")
    log = []

    for epoch in range(1, EPOCHS+1):
        model.train()
        running = 0.0
        for x, y in dl_tr:
            x = x.to(DEVICE)
            y = y.to(DEVICE) if hasattr(y, "to") else torch.as_tensor(y, device=DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            running += loss.item()*x.size(0)
        train_loss = running/len(dl_tr.dataset)
        va_acc, va_f1 = evaluate(model, dl_va, DEVICE)
        scheduler.step()

        log.append({"epoch": epoch, "train_loss": train_loss, "val_acc": va_acc, "val_f1": va_f1})
        print(f"[{epoch:02d}] loss={train_loss:.4f}  val_acc={va_acc:.4f}  val_f1={va_f1:.4f}")

        if va_f1 > best_f1:
            best_f1 = va_f1
            torch.save({"model": model.state_dict(), "class_to_idx": class_to_idx}, best_path)

    pd.DataFrame(log).to_csv(os.path.join(OUT, "log.csv"), index=False)

    # Test (best model ile)
    ckpt = torch.load(best_path, map_location=DEVICE)
    model.load_state_dict(ckpt["model"])
    te_acc, te_f1 = evaluate(model, dl_te, DEVICE)
    with open(os.path.join(OUT, "test_metrics.json"), "w") as f:
        json.dump({"test_acc": te_acc, "test_f1": te_f1}, f, indent=2)
    print(f"TEST  acc={te_acc:.4f}  f1={te_f1:.4f}")

if __name__ == "__main__":
    main()
