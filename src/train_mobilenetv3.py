# train_mobilenetv3_advanced.py
import os
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset, Dataset

from dataset_mnet import DrowsyFaceDataset
from model_mobilenetv3 import create_mobilenet_v3


NUM_CLASSES = 2  # non_drowsy, drowsy


# ===============================
# 1. Đặt seed cho reproducible
# ===============================
def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# =========================================
# 2. Wrapper để augmentation + normalize
# =========================================
class AugNormWrapper(Dataset):
    """
    Bọc quanh DrowsyFaceDataset:
      - Áp dụng augmentation (nếu is_train=True)
      - Chuẩn hóa theo mean/std ImageNet
    Giả định:
      - base_ds[i] -> (img, label) với img là tensor float32 [C,H,W] trong [0,1].
    """
    def __init__(self, base_ds: Dataset, img_size: int = 160, is_train: bool = True):
        self.base_ds = base_ds
        self.is_train = is_train
        self.img_size = img_size

        # mean/std chuẩn cho MobileNetV3 (ImageNet)
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    def __len__(self):
        return len(self.base_ds)

    def __getitem__(self, idx):
        img, label = self.base_ds[idx]

        # Đảm bảo kiểu & range
        if not torch.is_tensor(img):
            img = torch.from_numpy(img)
        img = img.float()
        if img.max() > 1.5:  # kiểu 0-255
            img = img / 255.0

        # Resize về img_size nếu dataset chưa làm
        _, h, w = img.shape
        if (h, w) != (self.img_size, self.img_size):
            img = torch.nn.functional.interpolate(
                img.unsqueeze(0),
                size=(self.img_size, self.img_size),
                mode="bilinear",
                align_corners=False,
            ).squeeze(0)

        # ==============================
        # AUGMENTATION (chỉ train)
        # ==============================
        if self.is_train:
            # Random horizontal flip
            if torch.rand(1).item() < 0.5:
                img = torch.flip(img, dims=[2])  # flip theo chiều ngang

            # Random brightness & contrast nhẹ
            if torch.rand(1).item() < 0.5:
                # brightness: nhân thêm hệ số 0.8–1.2
                b_factor = 0.8 + 0.4 * torch.rand(1).item()
                img = img * b_factor

                # contrast: tuyến tính quanh mean
                c_factor = 0.8 + 0.4 * torch.rand(1).item()
                mean_pix = img.mean()
                img = (img - mean_pix) * c_factor + mean_pix

            # Random Gaussian noise nhẹ
            if torch.rand(1).item() < 0.3:
                noise = torch.randn_like(img) * 0.02
                img = img + noise

            # Cắt về [0,1] cho chắc
            img = torch.clamp(img, 0.0, 1.0)

        # ==============================
        # NORMALIZE theo ImageNet
        # ==============================
        img = (img - self.mean) / self.std

        return img, label


# ===============================
# 3. Hàm train chính
# ===============================
def main():
    set_seed(42)

    DATA_DIR = r"D:\BCTN\DMS_DriverFatigue\images"
    IMG_SIZE = 160
    BATCH_SIZE = 64
    EPOCHS = 30           # cho train lâu hơn 1 chút
    VAL_RATIO = 0.2

    # Thiết bị
    if torch.cuda.is_available():
        device = torch.device("cuda:0")
        print("🚀 Using GPU:", torch.cuda.get_device_name(0))
    else:
        device = torch.device("cpu")
        print("⚠ CUDA not available, dùng CPU")

    # ===============================
    # 3.1. Dataset gốc (KHÔNG augment)
    # ===============================
    base_ds = DrowsyFaceDataset(DATA_DIR, img_size=IMG_SIZE, is_train=False)
    n_total = len(base_ds)
    print("Total samples:", n_total)

    # ===============================
    # 3.2. Chia train/val ngẫu nhiên theo index
    #  (sau này nếu chia theo video/subject,
    #   chỉ cần thay đoạn tạo train_idxs & val_idxs)
    # ===============================
    idxs = np.arange(n_total)
    np.random.seed(42)
    np.random.shuffle(idxs)

    n_val = int(VAL_RATIO * n_total)
    val_idxs = idxs[:n_val]
    train_idxs = idxs[n_val:]

    train_base = Subset(base_ds, train_idxs)
    val_base   = Subset(base_ds, val_idxs)

    # Bọc augmentation + normalize
    train_ds = AugNormWrapper(train_base, img_size=IMG_SIZE, is_train=True)
    val_ds   = AugNormWrapper(val_base,   img_size=IMG_SIZE, is_train=False)

    print("Train size:", len(train_ds), "| Val size:", len(val_ds))

    # ===============================
    # 3.3. DataLoader
    # ===============================
    pin = (device.type == "cuda")
    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE,
        shuffle=True, num_workers=4, pin_memory=pin
    )
    val_loader = DataLoader(
        val_ds, batch_size=BATCH_SIZE,
        shuffle=False, num_workers=4, pin_memory=pin
    )

    # ===============================
    # 3.4. Tính class weights (CHỈ trên train)
    # ===============================
    train_labels = []
    for i in range(len(train_base)):
        _, lbl = train_base[i]
        train_labels.append(int(lbl))

    train_labels = torch.tensor(train_labels, dtype=torch.long)
    counts = torch.bincount(train_labels, minlength=NUM_CLASSES)
    print("Train class counts:", counts.tolist())

    # Tránh chia cho 0 nếu lớp nào đó rất ít
    counts = torch.clamp(counts, min=1)
    class_weights = 1.0 / counts.float()
    class_weights = class_weights / class_weights.sum() * NUM_CLASSES
    print("Class weights:", class_weights.tolist())

    # ===============================
    # 3.5. Model, loss, optimizer, scheduler
    # ===============================
    model = create_mobilenet_v3(num_classes=NUM_CLASSES, pretrained=True).to(device)

    # Label smoothing nhẹ để giảm overfitting
    criterion = nn.CrossEntropyLoss(
        weight=class_weights.to(device),
        label_smoothing=0.05
    )

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=1e-4, weight_decay=1e-4
    )

    # Scheduler: nếu val_acc không cải thiện -> giảm lr
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2, verbose=True
    )

    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))

    best_acc = 0.0
    patience = 6          # early stop
    no_improve = 0

    models_dir = os.path.join("..", "models")
    os.makedirs(models_dir, exist_ok=True)
    best_path = os.path.join(models_dir, "mnetv3_best.pth")
    last_path = os.path.join(models_dir, "mnetv3_last.pth")

    # ===============================
    # 3.6. Vòng lặp train
    # ===============================
    for epoch in range(1, EPOCHS + 1):
        # --- TRAIN ---
        model.train()
        total, correct, loss_sum = 0, 0, 0.0

        for imgs, labels in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad()
            with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
                outputs = model(imgs)
                loss = criterion(outputs, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            loss_sum += loss.item() * imgs.size(0)
            preds = outputs.argmax(1)
            correct += preds.eq(labels).sum().item()
            total += labels.size(0)

        train_acc = correct / total
        train_loss = loss_sum / total

        # --- VALIDATION ---
        model.eval()
        val_correct, val_total = 0, 0
        val_loss_sum = 0.0

        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs = imgs.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)

                with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
                    outputs = model(imgs)
                    loss = criterion(outputs, labels)

                val_loss_sum += loss.item() * imgs.size(0)
                preds = outputs.argmax(1)
                val_correct += preds.eq(labels).sum().item()
                val_total += labels.size(0)

        val_acc = val_correct / val_total
        val_loss = val_loss_sum / val_total

        print(
            f"Epoch {epoch:02d} | "
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.3f} | "
            f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.3f}"
        )

        # Scheduler cập nhật theo val_acc
        scheduler.step(val_acc)

        # --- Lưu model tốt nhất ---
        torch.save(model.state_dict(), last_path)  # luôn lưu last
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), best_path)
            print("   💾 Saved BEST model!")
            no_improve = 0
        else:
            no_improve += 1

        # --- Early stopping ---
        if no_improve >= patience:
            print(f"⏹ Early stop tại epoch {epoch} (không cải thiện {patience} epoch liên tiếp)")
            break

    print("\n✅ Done. Best Val Acc =", best_acc)

    # ==================================
    # 3.7. Đánh giá chi tiết trên val
    # ==================================
    print("\n🔎 Đánh giá chi tiết trên tập VAL (dùng model BEST)...")
    # load best model
    model.load_state_dict(torch.load(best_path, map_location=device))
    model.eval()

    cm = torch.zeros((NUM_CLASSES, NUM_CLASSES), dtype=torch.long)  # [true, pred]

    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            outputs = model(imgs)
            preds = outputs.argmax(1)

            for t, p in zip(labels.view(-1), preds.view(-1)):
                cm[t.long(), p.long()] += 1

    print("Confusion matrix (rows=true, cols=pred):")
    print(cm)

    # Tính precision, recall, F1 cho từng lớp
    for cls in range(NUM_CLASSES):
        tp = cm[cls, cls].item()
        fp = cm[:, cls].sum().item() - tp
        fn = cm[cls, :].sum().item() - tp

        precision = tp / (tp + fp + 1e-8)
        recall = tp / (tp + fn + 1e-8)
        f1 = 2 * precision * recall / (precision + recall + 1e-8)

        print(
            f"Class {cls}: "
            f"Precision={precision:.3f}, Recall={recall:.3f}, F1={f1:.3f}"
        )


if __name__ == "__main__":
    main()
