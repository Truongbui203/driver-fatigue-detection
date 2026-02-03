# eval_mnetv3_images_detailed.py
# Đánh giá chi tiết model mnetv3_images_best.pth trên bộ:
#   D:\BCTN\DMS_DriverFatigue\images_test\Drowsy / Non Drowsy
# In ra: accuracy, precision/recall từng lớp, liệt kê ảnh đoán sai.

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

DEVICE   = "cuda" if torch.cuda.is_available() else "cpu"
IMG_SIZE = 128

CLASS_NAMES   = ["Non Drowsy", "Drowsy"]
CLASS_TO_IDX  = {"Non Drowsy": 0, "Drowsy": 1}
IDX_TO_CLASS  = {0: "Non Drowsy", 1: "Drowsy"}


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
            transforms.Normalize((0.485,0.456,0.406),
                                 (0.229,0.224,0.225)),
        ])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        img = self.tf(img)
        label = self.labels[idx]
        return img, label, self.paths[idx]


def main():
    ds = TestDataset(TEST_DIR)
    loader = DataLoader(ds, batch_size=64, shuffle=False)

    print(f"[INFO] Số ảnh test: {len(ds)}")

    model = create_mobilenet_v3(num_classes=2)

    state = torch.load(MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(state)
    model.to(DEVICE)
    model.eval()

    total = 0
    correct = 0

    cm = np.zeros((2, 2), dtype=int)
    misclassified = []  # (path, true, pred)

    with torch.no_grad():
        for x, y, paths in loader:
            x = x.to(DEVICE)
            y = y.to(DEVICE)

            logits = model(x)
            pred = logits.argmax(1)

            correct += (pred == y).sum().item()
            total += y.size(0)

            y_np = y.cpu().numpy()
            p_np = pred.cpu().numpy()
            for t, pth, p in zip(y_np, paths, p_np):
                cm[t, p] += 1
                if t != p:
                    misclassified.append((pth, IDX_TO_CLASS[t], IDX_TO_CLASS[p]))

    acc = correct / total if total > 0 else 0.0
    print(f"\n[RESULT] Test Accuracy = {acc:.4f} ({correct}/{total})")
    print("\nConfusion matrix (rows = true, cols = pred):")
    print("              Pred Non   Pred Drowsy")
    print(f"True Non   :   {cm[0,0]:4d}         {cm[0,1]:4d}")
    print(f"True Drowsy:   {cm[1,0]:4d}         {cm[1,1]:4d}")

    # Tính precision, recall, F1 cho từng lớp
    for i, cls in enumerate(CLASS_NAMES):
        TP = cm[i, i]
        FP = cm[:, i].sum() - TP
        FN = cm[i, :].sum() - TP

        precision = TP / (TP + FP) if (TP + FP) > 0 else 0.0
        recall    = TP / (TP + FN) if (TP + FN) > 0 else 0.0
        f1        = (2*precision*recall/(precision+recall)
                     if (precision+recall) > 0 else 0.0)

        print(f"\nClass: {cls}")
        print(f"  Precision: {precision:.4f}")
        print(f"  Recall   : {recall:.4f}")
        print(f"  F1-score : {f1:.4f}")

    # Liệt kê vài ảnh đoán sai
    print("\n===== MISCLASSIFIED SAMPLES (tối đa 20) =====")
    for i, (path, true_name, pred_name) in enumerate(misclassified[:20]):
        print(f"{i+1:02d}. {os.path.basename(path)} | true={true_name} | pred={pred_name}")

    print(f"\nTổng số ảnh đoán sai: {len(misclassified)}")


if __name__ == "__main__":
    main()
