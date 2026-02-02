import os, json, shutil, numpy as np, cv2, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch, torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms as T
from torchvision.models import resnet50, ResNet50_Weights

CSV = "data/processed/meta/splits.csv"
CKPT = "outputs/cls/best.pt"
STATS = "data/processed/meta/stats.json"
OUT_DIR = "reports/figures"
BAD_DIR = "reports/misclassified"
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(BAD_DIR, exist_ok=True)

def imread_unicode(p):
    # Windows'ta Türkçe yol güvencesi
    return cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_UNCHANGED)

def load_model(device):
    ckpt = torch.load(CKPT, map_location=device)
    c2i = ckpt["class_to_idx"]; i2c = {v:k for k,v in c2i.items()}
    m = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
    m.fc = nn.Linear(m.fc.in_features, len(c2i))
    m.load_state_dict(ckpt["model"]); m.to(device).eval()
    return m, i2c

def build_transform():
    s = json.load(open(STATS))
    mean, std, sz = s["mean"], s["std"], s["img_size"]
    if isinstance(mean,(int,float)) or len(mean)==1: mean=[mean]*3; std=[std]*3
    return T.Compose([T.ToPILImage(), T.Resize((sz,sz)), T.ToTensor(), T.Normalize(mean,std)])

@torch.no_grad()
def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    m, i2c = load_model(device)
    TFM = build_transform()

    df = pd.read_csv(CSV); df = df[df["split"]=="test"].reset_index(drop=True)
    rows = []
    bad_paths = []
    for _, r in df.iterrows():
        p = r["path"]; g = r["label"]
        img = imread_unicode(p)
        if img is None: continue
        if img.ndim==2: img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        else: img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        x = TFM(img).unsqueeze(0).to(device)
        probs = F.softmax(m(x), dim=1)[0].cpu().numpy()
        pred_idx = probs.argmax(); pred = i2c[pred_idx]
        conf = float(probs[pred_idx])
        rows.append({"path": p, "gt": g, "pred": pred, "confidence": conf})
        if pred != g:
            dst = os.path.join(BAD_DIR, os.path.basename(p))
            shutil.copy2(p, dst)
            bad_paths.append((p, g, pred, conf))

    out_csv = os.path.join(OUT_DIR, "Cizelge_4_toplu_inference.csv")
    pd.DataFrame(rows).to_csv(out_csv, index=False, encoding="utf-8-sig")
    print("Kaydedildi:", out_csv)
    print("Yanlış sınıflanan sayısı:", sum(1 for r in rows if r["gt"]!=r["pred"]))

    # küçük bir grid: yanlış sınıflanan ilk 9 görüntü
    if bad_paths:
        import math
        n = min(9, len(bad_paths))
        plt.figure(figsize=(8,8))
        for i,(p,g,pr,cf) in enumerate(bad_paths[:n], start=1):
            im = imread_unicode(p)
            if im is None: continue
            if im.ndim==2: im = cv2.cvtColor(im, cv2.COLOR_GRAY2RGB)
            else: im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
            plt.subplot(3,3,i); plt.imshow(im); plt.axis("off")
            plt.title(f"gt:{g}\npred:{pr} ({cf*100:.1f}%)", fontsize=8)
        plt.tight_layout()
        out_grid = os.path.join(OUT_DIR, "Sekil_9_yanlis_ornekler_grid.png")
        plt.savefig(out_grid, dpi=300)
        plt.close()
        print("Yanlış örnek grid kaydedildi:", out_grid)

if __name__ == "__main__":
    main()
