import os, json, cv2, torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms as T
from torchvision.models import resnet50, ResNet50_Weights
import matplotlib.pyplot as plt

CKPT_PATH = "outputs/cls/best.pt"
STATS_JSON = "data/processed/meta/stats.json"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def load_model(ckpt_path, device=DEVICE):
    ckpt = torch.load(ckpt_path, map_location=device)
    class_to_idx = ckpt["class_to_idx"]
    idx_to_class = {v:k for k,v in class_to_idx.items()}

    model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
    model.fc = nn.Linear(model.fc.in_features, len(class_to_idx))
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    return model, idx_to_class

def build_transform():
    stats = json.load(open(STATS_JSON))
    mean, std, sz = stats["mean"], stats["std"], stats["img_size"]
    if isinstance(mean, (int,float)) or len(mean)==1:
        mean, std = [mean]*3, [std]*3
    return T.Compose([
        T.ToPILImage(),
        T.Resize((sz,sz)),
        T.ToTensor(),
        T.Normalize(mean, std)
    ])

def predict_image(img_path, model, idx_to_class, device=DEVICE):
    transform = build_transform()
    img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(img_path)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    else:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    x = transform(img).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(x)
        probs = F.softmax(logits, dim=1)[0].cpu().numpy()

    pred_idx = probs.argmax()
    pred_class = idx_to_class[pred_idx]
    return pred_class, probs, img

def main(img_path):
    model, idx_to_class = load_model(CKPT_PATH)
    pred_class, probs, img = predict_image(img_path, model, idx_to_class)

    print(f"Tahmin: {pred_class}")
    for i, cls in idx_to_class.items():
        print(f"  {cls}: {probs[i]*100:.2f}%")

    # Görseli kaydet
    plt.imshow(img)
    plt.axis("off")
    plt.title(f"Tahmin: {pred_class}", fontsize=12)
    os.makedirs("reports/figures", exist_ok=True)
    out_path = os.path.join("reports/figures", "Sekil_7_ornek_tahmin.png")
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Görsel kaydedildi: {out_path}")

if __name__ == "__main__":
    # örnek kullanım: python -m src.infer "data/raw/Testing/glioma/Te-gl_001.jpg"
    import sys
    if len(sys.argv) < 2:
        print("Kullanım: python -m src.infer <gorsel_yolu>")
    else:
        main(sys.argv[1])
