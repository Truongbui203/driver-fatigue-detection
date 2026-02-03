# train_mobilenetv3_images.py
# Train MobileNetV3 trên bộ ảnh:
#   D:\BCTN\DMS_DriverFatigue\images\Drowsy
#   D:\BCTN\DMS_DriverFatigue\images\Non Drowsy
#
# Model tốt nhất sẽ lưu ở:
#   D:\BCTN\DMS_DriverFatigue\models\mnetv3_images_best.pth

import os
import random
import numpy as np
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torch.optim as optim
from torchvision import transforms

from model_mobilenetv3 import create_mobilenet_v3


# ===== ĐƯỜNG DẪN =====
BASE_DIR   = r"D:\BCTN\DMS_DriverFatigue"
IMG_DIR    = os.path.join(BASE_DIR, "images")
SAVE_MODEL = os.path.join(BASE_DIR, "models", "mnetv3_images_best.pth")


# ===== 1. SET SEED CHO ỔN ĐỊNH =====
def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ===== 2. DATASET =====
class DrowsyImageDataset(Dataset):
    """
    Dataset đọc ảnh từ:
      images/
        Drowsy/
        Non Drowsy/
    Chia train/val theo tỉ lệ val_ratio.
    """
    def __init__(self, root_dir, split="train", img_size=128, val_ratio=0.2):
        self.root_dir = root_dir
        self.img_size = img_size

        # Cố định mapping: 0 = Non Drowsy, 1 = Drowsy
        self.class_names = ["Non Drowsy", "Drowsy"]
        self.class_to_idx = {c: i for i, c in enumerate(self.class_names)}

        all_samples = []
        for cname in self.class_names:
            cdir = os.path.join(root_dir, cname)
            if not os.path.isdir(cdir):
                raise RuntimeError(f"Không tìm thấy thư mục: {cdir}")
            for fname in os.listdir(cdir):
                if fname.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                    all_samples.append((os.path.join(cdir, fname),
                                        self.class_to_idx[cname]))

        # shuffle & split
        random.shuffle(all_samples)
        split_idx = int(len(all_samples) * (1 - val_ratio))
        if split == "train":
            self.samples = all_samples[:split_idx]
        else:
            self.samples = all_samples[split_idx:]

        # Augmentation cho train, chỉ resize + normalize cho val
        mean = (0.485, 0.456, 0.406)
        std  = (0.229, 0.224, 0.225)

        if split == "train":
            self.transform = transforms.Compose([
                transforms.Resize((img_size, img_size)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(brightness=0.2, contrast=0.2),
                transforms.RandomRotation(degrees=10),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ])
        else:
            self.transform = transforms.Compose([
                transforms.Resize((img_size, img_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        img = self.transform(img)
        label = torch.tensor(label, dtype=torch.long)
        return img, label


# ===== 3. HÀM TÍNH CLASS WEIGHT (nếu lệch lớp) =====
def get_class_weights(dataset: DrowsyImageDataset):
    counts = [0, 0]
    for _, label in dataset.samples:
        counts[label] += 1
    counts = np.array(counts, dtype=np.float32)
    # weight = 1 / freq (chuẩn hoá lại cho đẹp)
    weights = 1.0 / (counts + 1e-6)
    weights = weights / weights.sum() * 2.0   # tổng ~2 (2 lớp)
    print(f"Class counts: Non Drowsy={counts[0]}, Drowsy={counts[1]}")
    print(f"Class weights: {weights}")
    return torch.tensor(weights, dtype=torch.float32)


# ===== 4. TRAIN LOOP =====
def train():
    set_seed(42)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Device: {device}")

    img_size = 128
    batch_size = 64
    num_epochs = 20
    lr = 1e-4
    patience = 5  # early stopping

    # ----- Dataset & Loader -----
    train_ds = DrowsyImageDataset(IMG_DIR, split="train",
                                  img_size=img_size, val_ratio=0.2)
    val_ds   = DrowsyImageDataset(IMG_DIR, split="val",
                                  img_size=img_size, val_ratio=0.2)

    train_loader = DataLoader(train_ds, batch_size=batch_size,
                              shuffle=True, num_workers=4, pin_memory=True)
    val_loader   = DataLoader(val_ds, batch_size=batch_size,
                              shuffle=False, num_workers=4, pin_memory=True)

    # ----- Model -----
    model = create_mobilenet_v3(num_classes=2)
    model.to(device)

    # ----- Loss với class_weight (nếu dữ liệu lệch) -----
    class_weights = get_class_weights(train_ds).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2, verbose=True
    )

    best_val_acc = 0.0
    best_val_loss = float("inf")
    no_improve_epochs = 0

    for epoch in range(1, num_epochs + 1):
        # ===== TRAIN =====
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for imgs, labels in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad()
            logits = model(imgs)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * labels.size(0)
            preds = logits.argmax(dim=1)
            train_correct += (preds == labels).sum().item()
            train_total += labels.size(0)

        train_loss /= train_total
        train_acc = train_correct / train_total

        # ===== VALIDATION =====
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs = imgs.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)

                logits = model(imgs)
                loss = criterion(logits, labels)

                val_loss += loss.item() * labels.size(0)
                preds = logits.argmax(dim=1)
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)

        val_loss /= val_total
        val_acc = val_correct / val_total

        scheduler.step(val_loss)

        print(f"Epoch {epoch:02d}/{num_epochs} | "
              f"Train Loss: {train_loss:.4f} Acc: {train_acc:.3f} | "
              f"Val Loss: {val_loss:.4f} Acc: {val_acc:.3f}")

        # ===== LƯU MODEL TỐT NHẤT =====
        improved = False
        if val_acc > best_val_acc + 1e-4:
            best_val_acc = val_acc
            improved = True
        if val_loss < best_val_loss - 1e-4:
            best_val_loss = val_loss
            improved = True

        if improved:
            torch.save(model.state_dict(), SAVE_MODEL)
            print(f"   💾 Saved BEST model to: {SAVE_MODEL}")
            no_improve_epochs = 0
        else:
            no_improve_epochs += 1
            print(f"   No improvement for {no_improve_epochs} epoch(s).")

        # ===== EARLY STOPPING =====
        if no_improve_epochs >= patience:
            print("[INFO] Early stopping triggered.")
            break

    print(f"[DONE] Best Val Acc = {best_val_acc:.4f}, Best Val Loss = {best_val_loss:.4f}")


if __name__ == "__main__":
    train()
