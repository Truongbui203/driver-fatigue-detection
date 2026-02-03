# eval_mnetv3_images.py
# Đánh giá model mnetv3_images_best.pth trên bộ:
#   D:\BCTN\DMS_DriverFatigue\images_test\Drowsy / Non Drowsy

import os
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import numpy as np

from model_mobilenetv3 import create_mobilenet_v3

BASE_DIR   = r"D:\BCTN\DMS_DriverFatigue"
TEST_DIR   = os.path.join(BASE_DIR, "images_test")
MODEL_PATH = os.path.join(BASE_DIR, "models", "mnetv3_images_best.pth")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMG_SIZE = 128

CLASS_NAMES = ["Non Drowsy", "Drowsy"]
CLASS_TO_IDX = {"Non Drowsy": 0, "Drowsy": 1}


class TestDataset(Dataset):
    def __init__(self, root):
        self.paths = []
        self.labels = []

        for cname in CLASS_NAMES:
            cdir = os.path.join(root, cname)
            if not os.path.isdir(cdir):
                raise RuntimeError(f"Không thấy thư mục: {cdir}")
            for f in os.listdir(cdir):
                if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                    self.paths.append(os.path.join(cdir, f))
                    self.labels.append(CLASS_TO_IDX[cname])

        self.tf = transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize((0.485,0.456,0.406),(0.229,0.224,0.225)),
        ])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        img = self.tf(img)
        label = self.labels[idx]
        return img, label


def main():
    ds = TestDataset(TEST_DIR)
    loader = DataLoader(ds, batch_size=64, shuffle=False)

    print(f"[INFO] Số ảnh test: {len(ds)}")

    model = create_mobilenet_v3(num_classes=2)
    state = torch.load(MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(state)
    model.to(DEVICE)
    model.eval()

    correct = 0
    total = 0

    # thêm confusion matrix đơn giản
    cm = np.zeros((2, 2), dtype=int)

    with torch.no_grad():
        for x, y in loader:
            x = x.to(DEVICE)
            y = y.to(DEVICE)

            logits = model(x)
            pred = logits.argmax(1)

            correct += (pred == y).sum().item()
            total += y.size(0)

            for t, p in zip(y.cpu().numpy(), pred.cpu().numpy()):
                cm[t, p] += 1

    acc = correct / total if total > 0 else 0.0
    print(f"[RESULT] Test Accuracy = {acc:.3f} ({correct}/{total})")
    print("Confusion matrix (rows = true, cols = pred):")
    print("          Pred Non   Pred Drowsy")
    print(f"True Non:   {cm[0,0]:4d}       {cm[0,1]:4d}")
    print(f"True Drow:  {cm[1,0]:4d}       {cm[1,1]:4d}")


if __name__ == "__main__":
    main()
