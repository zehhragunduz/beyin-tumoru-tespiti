import os, json
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # ekran olmadan kaydet
import matplotlib.pyplot as plt
from textwrap import fill

LOG_CSV = "outputs/cls/log.csv"
TEST_JSON = "outputs/cls/test_metrics.json"
OUT_DIR = "reports/figures"
os.makedirs(OUT_DIR, exist_ok=True)

# 6 cm yükseklik = 2.36 inç; okunabilirlik için ~1.8x genişlik
H_IN = 6 / 2.54
W_IN = H_IN * 2.2
DPI = 300

def save_fig_setup():
    plt.tight_layout()
    # tek tip marjin
    plt.subplots_adjust(left=0.15, right=0.95, top=0.9, bottom=0.22)

def fig_train_loss(df):
    plt.figure(figsize=(W_IN, H_IN), dpi=DPI)
    plt.plot(df["epoch"], df["train_loss"])
    plt.title("Eğitim Kayıp (Loss) Eğrisi", fontsize=10)
    plt.xlabel("Epoch", fontsize=9); plt.ylabel("Loss", fontsize=9)
    save_fig_setup()
    out = os.path.join(OUT_DIR, "Sekil_4_train_loss.png")
    plt.savefig(out, dpi=DPI); plt.close()
    return out

def fig_val_metrics(df):
    plt.figure(figsize=(W_IN, H_IN), dpi=DPI)
    plt.plot(df["epoch"], df["val_acc"], label="Val Accuracy")
    plt.plot(df["epoch"], df["val_f1"],  label="Val Macro-F1")
    plt.legend()
    plt.title("Doğrulama Metrikleri (Accuracy & Macro-F1)", fontsize=10)
    plt.xlabel("Epoch", fontsize=9); plt.ylabel("Skor", fontsize=9)
    save_fig_setup()
    out = os.path.join(OUT_DIR, "Sekil_5_val_metrics.png")
    plt.savefig(out, dpi=DPI); plt.close()
    return out

def fig_test_summary(test_dict):
    # Basit bir “özet görseli”
    acc = test_dict.get("test_acc", None)
    f1  = test_dict.get("test_f1", None)
    txt = []
    if acc is not None: txt.append(f"Test Accuracy: {acc*100:.2f}%")
    if f1  is not None: txt.append(f"Test Macro-F1: {f1*100:.2f}%")
    if not txt: txt = ["Test sonuçları bulunamadı."]
    txt = "\n".join(txt)

    plt.figure(figsize=(W_IN, H_IN), dpi=DPI)
    plt.axis("off")
    plt.text(0.5, 0.6, "Test Sonuç Özeti", ha="center", va="center",
             fontsize=12, fontweight="bold")
    plt.text(0.5, 0.35, fill(txt, 40), ha="center", va="center", fontsize=10)
    save_fig_setup()
    out = os.path.join(OUT_DIR, "Sekil_6_test_ozet.png")
    plt.savefig(out, dpi=DPI); plt.close()
    return out

def main():
    if not os.path.exists(LOG_CSV):
        raise SystemExit(f"Bulunamadı: {LOG_CSV}")
    if not os.path.exists(TEST_JSON):
        raise SystemExit(f"Bulunamadı: {TEST_JSON}")

    df = pd.read_csv(LOG_CSV)
    with open(TEST_JSON, "r") as f:
        test = json.load(f)

    p4 = fig_train_loss(df)
    p5 = fig_val_metrics(df)
    p6 = fig_test_summary(test)

    # Ek: Test metriklerini tablo olarak da kaydet (kanıtlayıcı çizelge)
    pd.DataFrame([test]).to_csv(
        os.path.join(OUT_DIR, "Cizelge_2_test_metrikleri.csv"),
        index=False, encoding="utf-8-sig"
    )

    print("Kaydedildi:")
    print("  Şekil 4 ->", p4)
    print("  Şekil 5 ->", p5)
    print("  Şekil 6 ->", p6)
    print("  Çizelge 2 -> reports/figures/Cizelge_2_test_metrikleri.csv")

if __name__ == "__main__":
    main()
