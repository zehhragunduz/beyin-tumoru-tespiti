# src/transforms.py
import json
from torchvision import transforms as T

STATS_PATH = "data/processed/meta/stats.json"

def get_stats():
    with open(STATS_PATH, "r") as f:
        s = json.load(f)
    mean, std, sz = s["mean"], s["std"], s["img_size"]
    if isinstance(mean, (int, float)) or (hasattr(mean, "__len__") and len(mean) == 1):
        mean = [mean]*3
        std  = [std]*3
    return mean, std, sz

def build_transforms(split: str = "train"):
    mean, std, sz = get_stats()
    if split == "train":
        return T.Compose([
            T.ToPILImage(),
            T.RandomResizedCrop(sz, scale=(0.9, 1.0), ratio=(0.9, 1.1)),
            T.RandomHorizontalFlip(p=0.5),
            T.RandomVerticalFlip(p=0.2),
            T.ToTensor(),
            T.Normalize(mean=mean, std=std),
        ])
    else:
        return T.Compose([
            T.ToPILImage(),
            T.Resize((sz, sz)),
            T.ToTensor(),
            T.Normalize(mean=mean, std=std),
        ])
