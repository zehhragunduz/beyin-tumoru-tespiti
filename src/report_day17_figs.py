import os
import json
import random
from glob import glob
import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # ekran gerekmeden kaydet
import matplotlib.pyplot as plt

# Yollar
CSV_SPLITS = "data/processed/meta/splits.csv"
STATS_JSON = "data/processed/meta/stats.json"
RAW_TRAIN  = "data/raw/Training"
PROC_IMG   = "data/processed/images"
OUT_DIR    = "reports/figures"

os.makedirs(OUT_DIR, exist_ok=True)

# 6 cm = 2.36 inç
H_IN = 6 / 2.54
# Görsel oranını korumak için makul bir genişlik (ör: 1.5x)
W_IN = H_IN * 1.5
DPI  = 300

def imread_rgb(p):
    im = cv2.imread(p, cv2.IMREAD_UNCHANGED)
    if im is None:
        return None
    if im.ndim == 2:
        im = cv2.cvtColor(im, cv2.COLOR_GRAY2RGB)
    else:
        if im.shape[2] == 4:
            im = im[..., :3]
        im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    return im

def save_img_figure(img, out_path, title=None):
    plt.figure(figsize=(W_IN, H_IN), dpi=DPI)
    plt.imshow(img)
    plt.axis("off")
    if title:
        plt.title(title, fontsize=9)
    plt.tight_layout(pad=0.05)
    plt.savefig(out_path, dpi=DPI)
    plt.close()

def main():
    # --- Şekil 2: İşlenmiş örnek (processed) ---
    df = pd.read_csv(CSV_SPLITS)
    df_train = df[df["split"] == "train"].reset_index(drop=True)
    if len(df_train) == 0:
        raise SystemExit("Train split boş görünüyor. Ön işleme çıktısını kontrol edin.")

    sample_row = df_train.sample(1, random_state=7).iloc[0]
    proc_path = sample_row["path"]
    proc_img  = imread_rgb(proc_path)
    if proc_img is None:
        raise SystemExit(f"İşlenmiş görüntü okunamadı: {proc_path}")

    out2 = os.path.join(OUT_DIR, "Sekil_2_islenmis_ornek.png")
    save_img_figure(proc_img, out2, title="İşlenmiş (Processed) MR Örneği")

    # --- Şekil 1: Ham örnek (raw) — aynı dosya adına göre arama ---
    stem = os.path.splitext(os.path.basename(proc_path))[0]
    # processed'e yazarken .jpg oluşturmuştuk; hamda aynı isimde orijinali bulmayı dene:
    exts = ("*.png","*.jpg","*.jpeg","*.bmp","*.tif","*.tiff")
    cand = []
    for cls_dir in glob(os.path.join(RAW_TRAIN, "*")):
        if not os.path.isdir(cls_dir): 
            continue
        for ext in exts:
            cand += glob(os.path.join(cls_dir, f"{stem}{ext}"))
    if not cand:
        # bulunamazsa raw içinden rastgele bir örnek al
        raw_all = []
        for cls_dir in glob(os.path.join(RAW_TRAIN, "*")):
            for ext in exts:
                raw_all += glob(os.path.join(cls_dir, ext))
        if not raw_all:
            raise SystemExit("RAW Training klasöründe görüntü bulunamadı.")
        raw_path = random.choice(raw_all)
    else:
        raw_path = cand[0]

    raw_img = imread_rgb(raw_path)
    out1 = os.path.join(OUT_DIR, "Sekil_1_ham_ornek.png")
    save_img_figure(raw_img, out1, title="Ham (Raw) MR Örneği")

    # --- Şekil 3: Sınıf dağılımı grafiği ---
    counts = (df.groupby(["split","label"]).size()
                .rename("adet")
                .reset_index())
    # Çizelge çıktısını da ayrıca kaydet (kanıtlayıcı tablo için)
    counts_pivot = counts.pivot(index="label", columns="split", values="adet").fillna(0).astype(int)
    counts_csv = os.path.join(OUT_DIR, "Cizelge_1_sinif_dagilimi.csv")
    counts_pivot.to_csv(counts_csv, encoding="utf-8-sig")

    # Grafik
    plt.figure(figsize=(W_IN*2.0, H_IN), dpi=DPI)  # dağılım için yatay daha geniş tutalım
    for sp_idx, sp in enumerate(sorted(df["split"].unique())):
        sub = counts[counts["split"] == sp]
        plt.bar(sub["label"] + f"\n({sp})", sub["adet"], label=sp)
    plt.ylabel("Adet")
    plt.title("Train/Val/Test Sınıf Dağılımı")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    out3 = os.path.join(OUT_DIR, "Sekil_3_sinif_dagilimi.png")
    plt.savefig(out3, dpi=DPI)
    plt.close()

    # Kısa özet
    print("Kaydedildi:")
    print(f"  Şekil 1 -> {out1}")
    print(f"  Şekil 2 -> {out2}")
    print(f"  Şekil 3 -> {out3}")
    print(f"  Çizelge 1 (CSV) -> {counts_csv}")

if __name__ == "__main__":
    main()
