# train_mobilenetv3_images_v2.py
# Train MobileNetV3 trên bộ ảnh:
#   D:\BCTN\DMS_DriverFatigue\images\Drowsy
#   D:\BCTN\DMS_DriverFatigue\images\Non Drowsy
#
# Model tốt nhất sẽ lưu ở:
#   D:\BCTN\DMS_DriverFatigue\models\a.pth
#
# Nâng cấp so với bản cũ:
#   - Chia train/val đúng chuẩn (không trùng ảnh)
#   - Giữ augmentation + class_weight
#   - Thêm scheduler, early stopping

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
SAVE_MODEL = os.path.join(BASE_DIR, "models", "a.pth")   # model mới: a.pth


# ===== 1. SET SEED CHO ỔN ĐỊNH =====
def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ===== 2. HÀM ĐỌC TOÀN BỘ DANH SÁCH ẢNH =====
def load_all_samples(root_dir):
    """
    Đọc:
      root_dir/
        Non Drowsy/
        Drowsy/
    Trả về:
      - all_samples: list[(full_path, label)]
      - class_names: ["Non Drowsy", "Drowsy"]
    """
    print(f"[INFO] Đang load ảnh từ: {root_dir}")
    class_names = ["Non Drowsy", "Drowsy"]
    class_to_idx = {c: i for i, c in enumerate(class_names)}

    all_samples = []
    for cname in class_names:
        cdir = os.path.join(root_dir, cname)
        if not os.path.isdir(cdir):
            raise RuntimeError(f"Không tìm thấy thư mục: {cdir}")
        for fname in os.listdir(cdir):
            if fname.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                all_samples.append((os.path.join(cdir, fname), class_to_idx[cname]))

    if len(all_samples) == 0:
        raise RuntimeError(f"Không tìm thấy ảnh trong {root_dir}")

    print(f"[INFO] Tổng số ảnh đọc được: {len(all_samples)}")
    return all_samples, class_names


# ===== 3. DATASET =====
class DrowsyImageDataset(Dataset):
    def __init__(self, samples, img_size=128, is_train=True):
        self.samples = samples
        self.img_size = img_size
        self.is_train = is_train

        mean = (0.485, 0.456, 0.406)
        std  = (0.229, 0.224, 0.225)

        if is_train:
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
        return img, torch.tensor(label, dtype=torch.long)


# ===== 4. CLASS WEIGHT =====
def get_class_weights(samples):
    counts = [0, 0]
    for _, label in samples:
        counts[label] += 1
    counts = np.array(counts, dtype=np.float32)

    weights = 1.0 / (counts + 1e-6)
    weights = weights / weights.sum() * 2.0

    print(f"[INFO] Class counts: Non Drowsy={counts[0]}, Drowsy={counts[1]}")
    print(f"[INFO] Class weights: {weights}")

    return torch.tensor(weights, dtype=torch.float32)


# ===== 5. TRAIN =====
def train():
    print(">>> BẮT ĐẦU train_mobilenetv3_images_v2.py")
    set_seed(42)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Device: {device}")

    img_size = 128
    batch_size = 64
    lr = 1e-4
    num_epochs = 25
    patience = 6

    # ----- Load ảnh -----
    all_samples, _ = load_all_samples(IMG_DIR)
    random.shuffle(all_samples)
    split = int(len(all_samples) * 0.8)
    train_samples = all_samples[:split]
    val_samples   = all_samples[split:]

    print(f"[INFO] Số ảnh Train: {len(train_samples)}, Val: {len(val_samples)}")

    train_ds = DrowsyImageDataset(train_samples, img_size=img_size, is_train=True)
    val_ds   = DrowsyImageDataset(val_samples,   img_size=img_size, is_train=False)

    # Nếu num_workers=4 gây lỗi im lặng trên Windows, có thể chỉnh về 0
    train_loader = DataLoader(
        train_ds, batch_size=batch_size,
        shuffle=True, num_workers=4, pin_memory=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size,
        shuffle=False, num_workers=4, pin_memory=True
    )

    # ----- Model -----
    model = create_mobilenet_v3(num_classes=2)
    model.to(device)

    # ----- Loss -----
    class_weights = get_class_weights(train_samples).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2, verbose=True
    )

    best_val_loss = float("inf")
    best_val_acc  = 0.0
    no_imp = 0

    print("[INFO] Bắt đầu train...")
    for epoch in range(1, num_epochs + 1):
        # ===== TRAIN =====
        model.train()
        tr_loss = 0.0
        tr_correct = 0
        tr_total = 0

        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)

            optimizer.zero_grad()
            logits = model(imgs)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            tr_loss += loss.item() * labels.size(0)
            tr_correct += (logits.argmax(1) == labels).sum().item()
            tr_total += labels.size(0)

        tr_loss /= tr_total
        tr_acc = tr_correct / tr_total

        # ===== VAL =====
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                logits = model(imgs)
                loss = criterion(logits, labels)

                val_loss += loss.item() * labels.size(0)
                val_correct += (logits.argmax(1) == labels).sum().item()
                val_total += labels.size(0)

        val_loss /= val_total
        val_acc = val_correct / val_total

        scheduler.step(val_loss)

        print(f"Epoch {epoch:02d}/{num_epochs} | "
              f"Train Loss {tr_loss:.4f} Acc {tr_acc:.3f} | "
              f"Val Loss {val_loss:.4f} Acc {val_acc:.3f}")

        # ===== SAVE MODEL =====
        improved = False
        if val_loss < best_val_loss - 1e-4:
            improved = True
            best_val_loss = val_loss
        if val_acc > best_val_acc + 1e-4:
            improved = True
            best_val_acc = val_acc

        if improved:
            torch.save(model.state_dict(), SAVE_MODEL)
            print(f"   💾 Saved BEST model to: {SAVE_MODEL}")
            no_imp = 0
        else:
            no_imp += 1
            print(f"   No improvement {no_imp}/{patience}")

        # ===== EARLY STOP =====
        if no_imp >= patience:
            print("[INFO] Early stopping.")
            break

    print(f"[DONE] Best Val Acc={best_val_acc:.4f} | Best Val Loss={best_val_loss:.4f}")


if __name__ == "__main__":
    train()
