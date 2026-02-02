import pandas as pd

CSV = "reports/figures/Cizelge_4_toplu_inference.csv"
df = pd.read_csv(CSV)

df["correct"] = (df["gt"] == df["pred"])
overall_acc = df["correct"].mean()

per_cls = df.groupby("gt")["correct"].mean().rename("accuracy").reset_index()
conf_pairs = (
    df[~df["correct"]]
    .groupby(["gt","pred"])
    .size()
    .rename("count")
    .reset_index()
    .sort_values("count", ascending=False)
)

bins = [0, 0.6, 0.8, 0.9, 0.95, 0.99, 1.01]
df["conf_bin"] = pd.cut(df["confidence"], bins=bins, right=False)
by_bin = df.groupby("conf_bin")["correct"].agg(["mean","count"]).reset_index().rename(columns={"mean":"bin_accuracy"})

print(f"Overall accuracy: {overall_acc*100:.2f}%")

per_cls.to_csv("reports/figures/Cizelge_5_sinif_bazli_dogruluk.csv", index=False, encoding="utf-8-sig")
conf_pairs.to_csv("reports/figures/Cizelge_6_en_cok_karisan_ciftler.csv", index=False, encoding="utf-8-sig")
by_bin.to_csv("reports/figures/Cizelge_7_guven_bazli_dogruluk.csv", index=False, encoding="utf-8-sig")
print("Kaydedildi: Cizelge_5, Cizelge_6, Cizelge_7")
