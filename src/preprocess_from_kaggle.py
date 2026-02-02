# src/preprocess_from_kaggle.py
import os, json, random, pathlib
from glob import glob
import cv2, numpy as np, pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit
from tqdm import tqdm

TRAIN_DIR = "data/raw/Training"
TEST_DIR  = "data/raw/Testing"
OUT_IMG_DIR = "data/processed/images"
META_DIR = "data/processed/meta"
SEED = 42
IMG_SIZE = 224

def list_from_root(root, labeled=True):
    rows = []
    if labeled:
        classes = sorted([d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))])
        for cls in classes:
            for p in glob(os.path.join(root, cls, "**", "*.*"), recursive=True):
                if p.lower().endswith((".png",".jpg",".jpeg",".bmp",".tif",".tiff")):
                    rows.append((p, cls))
    else:
        for p in glob(os.path.join(root, "**", "*.*"), recursive=True):
            if p.lower().endswith((".png",".jpg",".jpeg",".bmp",".tif",".tiff")):
                rows.append((p, "unknown"))
    return pd.DataFrame(rows, columns=["path","label"])

def has_label_dirs(root):
    subs = [d for d in os.listdir(root) if os.path.isdir(os.path.join(root,d))]
    return bool(subs)

def compute_channel_stats(paths, sample_k=1000):
    sel = random.sample(paths, min(sample_k, len(paths)))
    means, stds = [], []
    for p in sel:
        im = cv2.imread(p, cv2.IMREAD_UNCHANGED)
        if im is None: continue
        if im.ndim == 2: im = im[...,None]
        if im.ndim == 3 and im.shape[2] == 4: im = im[...,:3]
        if im.ndim == 3 and im.shape[2] == 3: im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        im = cv2.resize(im, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
        im = (im.astype(np.float32)/255.0)
        means.append(im.mean(axis=(0,1)))
        stds.append(im.std(axis=(0,1))+1e-8)
    mean = np.array(means).mean(axis=0).tolist()
    std = np.array(stds).mean(axis=0).tolist()
    return mean, std

def enhance_and_resize(img):
    if img.ndim == 2:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        img = clahe.apply(img)
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    else:
        if img.shape[2] == 4: img = img[...,:3]
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
        l,a,b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        l = clahe.apply(l)
        lab = cv2.merge([l,a,b])
        img = cv2.cvtColor(lab, cv2.COLOR_Lab2RGB)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    return img
# --- PATCH START ---

def load_rgb_resized(p, size):
    """Dosyayı oku, zorunlu olarak RGB'ye çevir ve size x size'a resize et. float32 [0,1] döner."""
    im = cv2.imread(p, cv2.IMREAD_UNCHANGED)
    if im is None:
        return None
    if im.ndim == 2:
        # grayscale -> RGB
        im = cv2.cvtColor(im, cv2.COLOR_GRAY2RGB)
    elif im.ndim == 3:
        if im.shape[2] == 4:
            im = im[..., :3]
        # BGR -> RGB
        im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    im = cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA)
    im = im.astype(np.float32) / 255.0
    return im

def compute_channel_stats(paths, sample_k=1000):
    # Her zaman 3 kanallı RGB üzerinden ort/std hesapla
    import random, numpy as np
    if not paths:
        # Güvenlik: boşsa ImageNet ort/std kullan
        return [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

    sel = random.sample(paths, min(sample_k, len(paths)))
    means, stds = [], []
    for p in sel:
        im = load_rgb_resized(p, IMG_SIZE)
        if im is None:
            continue
        means.append(im.mean(axis=(0, 1)))                 # (3,)
        stds.append(im.std(axis=(0, 1)) + 1e-8)            # (3,)
    if not means:  # tümü okunamadıysa fallback
        return [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
    mean = np.stack(means, axis=0).mean(axis=0).tolist()   # (3,)
    std  = np.stack(stds,  axis=0).mean(axis=0).tolist()   # (3,)
    return mean, std

# --- PATCH END ---

def save_img(p_in, p_out):
    im = cv2.imread(p_in, cv2.IMREAD_UNCHANGED)
    if im is None: return False
    im = enhance_and_resize(im)
    im = np.clip(im,0,255).astype(np.uint8)
    os.makedirs(os.path.dirname(p_out), exist_ok=True)
    cv2.imwrite(p_out, cv2.cvtColor(im, cv2.COLOR_RGB2BGR))
    return True

def main():
    random.seed(SEED); np.random.seed(SEED)
    os.makedirs(OUT_IMG_DIR, exist_ok=True); os.makedirs(META_DIR, exist_ok=True)

    # Training etiketi kesin var
    df_tr = list_from_root(TRAIN_DIR, labeled=True)

    # Train/Val ayrımı (stratified)
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=SEED)
    tr_idx, val_idx = next(sss.split(df_tr["path"], df_tr["label"]))
    df_train = df_tr.iloc[tr_idx].copy(); df_train["split"]="train"
    df_val   = df_tr.iloc[val_idx].copy(); df_val["split"]="val"

    # Testing etiketli mi?
    labeled_test = has_label_dirs(TEST_DIR)
    df_test = list_from_root(TEST_DIR, labeled=labeled_test)
    df_test["split"] = "test"

    df_all = pd.concat([df_train, df_val, df_test], axis=0).reset_index(drop=True)

    # Normalize istatistikleri (train üstünden)
    mean, std = compute_channel_stats(df_train["path"].tolist())
    with open(os.path.join(META_DIR, "stats.json"), "w") as f:
        json.dump({"mean": mean, "std": std, "img_size": IMG_SIZE}, f, indent=2)

    # Görselleri processed altına yaz
    out_rows = []
    for _, r in tqdm(df_all.iterrows(), total=len(df_all)):
        split, label = r["split"], r["label"]
        fname = pathlib.Path(r["path"]).stem + ".jpg"
        out_path = os.path.join(OUT_IMG_DIR, split, label, fname)
        if save_img(r["path"], out_path):
            out_rows.append([out_path, label, split])

    pd.DataFrame(out_rows, columns=["path","label","split"])\
      .to_csv(os.path.join(META_DIR, "splits.csv"), index=False)

    print("OK | Train:", (df_all['split']=='train').sum(),
          "| Val:", (df_all['split']=='val').sum(),
          "| Test:", (df_all['split']=='test').sum(),
          "| Test labeled:", labeled_test)

if __name__ == "__main__":
    main()
