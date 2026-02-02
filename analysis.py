# analysis.py
import pandas as pd
import matplotlib.pyplot as plt

# --- Yardımcı: 6 cm yüksekliğe göre (6 cm ≈ 2.36 inç)
H = 2.36  # inch
W = 6.0   # genişliği biraz daha büyük tutalım

# 1) Sınıf bazlı doğruluk (Cizelge_5)  -- sütunlar: gt, accuracy
df_acc = pd.read_csv("reports/figures/Cizelge_5_sinif_bazli_dogruluk.csv")
# x ekseninde 'gt' kullanılacak (class değil)
plt.figure(figsize=(W, H))
plt.bar(df_acc["gt"], df_acc["accuracy"])
plt.ylim(0.0, 1.0)
plt.title("Sınıf Bazlı Doğruluk")
plt.ylabel("Doğruluk")
plt.xlabel("Sınıf")
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig("reports/figures/Sekil_10_sinif_bazli_dogruluk.png", dpi=300)
plt.close()

# 2) En çok karışan çiftler (Cizelge_6) -- sütunlar: gt, pred, count
df_pairs = pd.read_csv("reports/figures/Cizelge_6_en_cok_karisan_ciftler.csv")
if len(df_pairs) > 0:
    df_pairs["pair"] = df_pairs["gt"] + " → " + df_pairs["pred"]
    plt.figure(figsize=(W, H))
    plt.barh(df_pairs["pair"], df_pairs["count"])
    plt.title("En Çok Karıştırılan Sınıf Çiftleri")
    plt.xlabel("Yanlış Sayısı")
    plt.ylabel("Sınıf Çifti")
    plt.tight_layout()
    plt.savefig("reports/figures/Sekil_11_karisan_ciftler.png", dpi=300)
    plt.close()
else:
    print("Not: Cizelge_6 boş görünüyor, Şekil 11 üretilmedi.")

# 3) Güven aralıklarına göre doğruluk (Cizelge_7) -- sütunlar: conf_bin, bin_accuracy, count
df_conf = pd.read_csv("reports/figures/Cizelge_7_guven_bazli_dogruluk.csv")
# conf_bin kategorik gelebilir; okunaklı eksen için string'e çevirelim
df_conf["conf_bin"] = df_conf["conf_bin"].astype(str)
plt.figure(figsize=(W, H))
plt.plot(df_conf["conf_bin"], df_conf["bin_accuracy"], marker="o")
plt.title("Güven Aralıklarına Göre Doğruluk")
plt.xlabel("Güven Skoru Aralığı")
plt.ylabel("Doğruluk")
plt.xticks(rotation=30)
plt.ylim(0.0, 1.0)
plt.tight_layout()
plt.savefig("reports/figures/Sekil_12_guven_dogruluk.png", dpi=300)
plt.close()

print("Şekil 10/11/12 kaydedildi.")
