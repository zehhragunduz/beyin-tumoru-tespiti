# src/datasets.py
import cv2
import pandas as pd
from torch.utils.data import Dataset

class BrainTumorClsDataset(Dataset):
    """
    splits.csv formatı: path,label,split
    split: 'train' | 'val' | 'test'
    """
    def __init__(self, csv_path, split, transform=None, class_to_idx=None):
        self.df = pd.read_csv(csv_path)
        self.df = self.df[self.df["split"] == split].reset_index(drop=True)
        self.transform = transform

        # sınıf eşlemesi: train'den türetmek en doğrusu
        if class_to_idx is None:
            classes = sorted(self.df["label"].unique().tolist())
            self.class_to_idx = {c: i for i, c in enumerate(classes)}
        else:
            self.class_to_idx = class_to_idx

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = cv2.imread(row["path"], cv2.IMREAD_UNCHANGED)
        if img is None:
            raise RuntimeError(f"Görüntü okunamadı: {row['path']}")
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        if self.transform is not None:
            img = self.transform(img)   # <-- sadece bu

        label = self.class_to_idx.get(row["label"], 0)
        return img, label

