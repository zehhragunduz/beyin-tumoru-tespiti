# app_gradio.py
# Basit Gradio arayüzü: MRI görseli yükle -> sınıf ve olasılıklar
import os, json, numpy as np, cv2, torch, torch.nn as nn, torch.nn.functional as F
from torchvision import transforms as T
from torchvision.models import resnet50, ResNet50_Weights
import gradio as gr

# Yol ayarları (proje düzenine göre)
CKPT = "outputs/cls/best.pt"
STATS = "data/processed/meta/stats.json"

def imread_unicode(p):
    """Windows'ta Türkçe karakterli yol güvenli okuma."""
    return cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_UNCHANGED)

def load_stats():
    with open(STATS, "r", encoding="utf-8") as f:
        s = json.load(f)
    mean, std, sz = s["mean"], s["std"], s["img_size"]
    # Tek kanal yazılmışsa 3 kanala genişlet
    if isinstance(mean, (int, float)) or (isinstance(mean, list) and len(mean) == 1):
        mean = [mean] * 3; std = [std] * 3
    return mean, std, sz

def build_transform():
    mean, std, sz = load_stats()
    return T.Compose([
        T.ToPILImage(),
        T.Resize((sz, sz)),
        T.ToTensor(),
        T.Normalize(mean, std),
    ])

def load_model(device):
    ckpt = torch.load(CKPT, map_location=device)
    class_to_idx = ckpt["class_to_idx"]
    idx_to_class = {v: k for k, v in class_to_idx.items()}
    m = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
    m.fc = nn.Linear(m.fc.in_features, len(class_to_idx))
    m.load_state_dict(ckpt["model"])
    m.to(device).eval()
    return m, idx_to_class

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL, IDX2C = load_model(DEVICE)
TFM = build_transform()

def preprocess_ndarray(img: np.ndarray) -> np.ndarray:
    # Gradio, görüntüyü zaten RGB ndarray olarak verir (H, W, 3).
    # Tek kanallıysa 3 kanala genişlet.
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    elif img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_RGBA2RGB)
    # Emin olmak için BGR değil RGB kullanıyoruz (Gradio RGB gönderiyor).
    return img

@torch.no_grad()
def infer_image(image: np.ndarray):
    """Gradio callback'i: image (numpy RGB) -> (tahmin, olasılıklar)"""
    if image is None:
        return {"Hata": 1.0}, "Görüntü yok"
    img = preprocess_ndarray(image)
    x = TFM(img).unsqueeze(0).to(DEVICE)
    logits = MODEL(x)
    probs = F.softmax(logits, dim=1)[0].cpu().numpy()

    # Sonuçları dict'e çevir (label -> probability), Gradio Label için
    labels = [IDX2C[i] for i in range(len(probs))]
    prob_dict = {lbl: float(probs[i]) for i, lbl in enumerate(range(len(probs)))}
    # Üstteki satır label yerine index kullandı, düzeltelim:
    prob_dict = {labels[i]: float(probs[i]) for i in range(len(probs))}

    pred_idx = int(np.argmax(probs))
    pred_label = labels[pred_idx]
    return prob_dict, f"Tahmin: {pred_label}"

# ---- Gradio UI ----
title = "Beyin Tümörü MRI Sınıflandırma Demo"
description = "Görsel yükleyin (MR). Model, sınıf olasılıklarını ve tahmini gösterir."

with gr.Blocks(title=title) as demo:
    gr.Markdown(f"## {title}\n{description}")
    with gr.Row():
        inp = gr.Image(type="numpy", label="MRI Görseli (jpg/png)")
        with gr.Column():
            out_label = gr.Label(num_top_classes=4, label="Olasılıklar")
            out_text  = gr.Textbox(label="Tahmin", interactive=False)
    gr.Examples(
        examples=[],
        inputs=[inp],
        label="Örnek görseller (istersen sonra ekleyebilirsin)"
    )
    btn = gr.Button("Tahmin Et")
    btn.click(infer_image, inputs=inp, outputs=[out_label, out_text])
    # Görsel yüklendiğinde otomatik tahmin istersen:
    inp.change(infer_image, inputs=inp, outputs=[out_label, out_text])

if __name__ == "__main__":
    # local URL: http://127.0.0.1:7860
    demo.launch(server_name="127.0.0.1", server_port=7860, show_error=True)
