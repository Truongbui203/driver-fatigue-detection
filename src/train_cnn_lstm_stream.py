# train_cnn_lstm_stream.py
import os
import cv2
import random
import time
import math

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms
from tqdm import tqdm

from model_cnn_lstm import CNNLSTMStreaming
from collections import defaultdict

# ================== CONFIG ==================
ROOTS = [
    r"D:\BCTN\DMS_DriverFatigue\images",
    r"D:\BCTN\DMS_DriverFatigue\images2",
]

CLASS_MAP = {
    "Non Drowsy": 0,
    "Drowsy": 1,
}

IMG_SIZE = 128
SEQ_LEN = 16          # ~0.5s nếu 30FPS, có thể tăng 24-32 cho 1s
STEP = 4              # stride giữa các sequence
BATCH_SIZE = 24       # bạn có thể tăng nếu GPU khỏe
NUM_EPOCHS = 10       # train lâu nhưng có thể dừng sớm nếu val_acc bão hòa

LR = 1e-4
WEIGHT_DECAY = 1e-5

VAL_RATIO = 0.2
NUM_WORKERS = 4

SAVE_PATH = r"D:\BCTN\DMS_DriverFatigue\models\cnn_lstm_stream.pth"

# Early stopping
PATIENCE = 5  # nếu val_acc không cải thiện 5 epoch liên tiếp thì dừng

# Chuẩn hóa ImageNet (đúng với MobileNetV3 pretrained)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]
# ===========================================


def get_person_id(path: str) -> str:
    """
    Lấy mã người/clip từ tên file.

    - images/:  001_glasses_sleepyCombination_599_drowsy.jpg -> '001'
    - images2/: A0001.png, a0001.png -> 'A'
    """
    name = os.path.basename(path)
    name_noext = os.path.splitext(name)[0]

    # Trường hợp kiểu 001_glasses_sleepy...
    if '_' in name_noext and name_noext[0].isdigit():
        return name_noext.split('_')[0]

    # Trường hợp A0001, a0001 -> lấy các chữ cái đầu (A / a)
    i = 0
    while i < len(name_noext) and name_noext[i].isalpha():
        i += 1
    pid = name_noext[:i] if i > 0 else name_noext

    pid = pid.upper()
    if pid == "":
        pid = name_noext.upper()  # fallback
    return pid


def build_sequence_grouped():
    """
    Trả về:
        groups: dict[person_id] -> list[(seq_paths, label)]
    Trong đó seq_paths là list gồm SEQ_LEN frame liên tiếp.
    """
    groups = defaultdict(list)

    for root in ROOTS:
        for cls_name, label in CLASS_MAP.items():
            folder = os.path.join(root, cls_name)
            if not os.path.isdir(folder):
                print(f"[WARN] Folder not found: {folder}")
                continue

            files = [
                os.path.join(folder, f)
                for f in os.listdir(folder)
                if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))
            ]
            files.sort()

            if len(files) < SEQ_LEN:
                continue

            for start in range(0, len(files) - SEQ_LEN + 1, STEP):
                seq = files[start:start + SEQ_LEN]

                # Check nhanh: nếu có file không tồn tại thì bỏ sequence (phòng dữ liệu lỗi)
                if any(not os.path.exists(p) for p in seq):
                    continue

                pid = get_person_id(seq[0])
                groups[pid].append((seq, label))

    total_seqs = sum(len(v) for v in groups.values())
    print(f"[INFO] Total persons/clips: {len(groups)}")
    print(f"[INFO] Total sequence samples: {total_seqs}")

    return groups


class SeqImageDataset(Dataset):
    def __init__(self, seq_list, img_size=128, train=True):
        self.seq_list = seq_list
        self.img_size = img_size
        self.train = train

        # augmentation: thêm cả blur nhẹ + normalize ImageNet
        if train:
            self.transform = transforms.Compose([
                transforms.ToPILImage(),
                transforms.RandomResizedCrop(img_size, scale=(0.8, 1.0)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(brightness=0.3, contrast=0.3),
                transforms.RandomApply(
                    [transforms.GaussianBlur(kernel_size=3)],
                    p=0.3
                ),
                transforms.ToTensor(),  # [0,1]
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ])
        else:
            self.transform = transforms.Compose([
                transforms.ToPILImage(),
                transforms.Resize((img_size, img_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ])

    def __len__(self):
        return len(self.seq_list)

    def _load_img(self, path):
        img = cv2.imread(path)
        if img is None:
            # trường hợp đọc lỗi -> tạo ảnh đen
            img = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (self.img_size, self.img_size))
        img = self.transform(img)  # Tensor CxHxW, đã normalize
        return img

    def __getitem__(self, idx):
        seq_paths, label = self.seq_list[idx]
        frames = [self._load_img(p) for p in seq_paths]
        frames = torch.stack(frames, dim=0)  # (T,3,H,W)
        label = torch.tensor(label, dtype=torch.long)
        return frames, label


def train_epoch(model, loader, device, criterion, optimizer):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(loader, desc="Epoch [train]", ncols=100)
    for x_seq, y in pbar:
        x_seq = x_seq.to(device)  # (B,T,3,H,W)
        y = y.to(device)

        optimizer.zero_grad()
        logits = model(x_seq)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * y.size(0)
        _, preds = torch.max(logits, 1)
        correct += (preds == y).sum().item()
        total += y.size(0)

        pbar.set_postfix({
            "loss": f"{loss.item():.4f}",
            "acc": f"{correct / total:.4f}"
        })

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


def eval_epoch(model, loader, device, criterion):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        pbar = tqdm(loader, desc="Epoch [val]", ncols=100)
        for x_seq, y in pbar:
            x_seq = x_seq.to(device)
            y = y.to(device)

            logits = model(x_seq)
            loss = criterion(logits, y)

            running_loss += loss.item() * y.size(0)
            _, preds = torch.max(logits, 1)
            correct += (preds == y).sum().item()
            total += y.size(0)

            pbar.set_postfix({
                "loss": f"{loss.item():.4f}",
                "acc": f"{correct / total:.4f}"
            })

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


def main():
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    # ====== XÂY DỰNG SEQUENCE VÀ CHIA THEO PERSON/CLIP ======
    groups = build_sequence_grouped()  # dict: pid -> list[(seq, label)]

    all_pids = list(groups.keys())
    random.shuffle(all_pids)

    n_person_total = len(all_pids)
    n_person_val = max(1, int(n_person_total * VAL_RATIO))

    val_pids = set(all_pids[:n_person_val])
    train_pids = set(all_pids[n_person_val:])

    train_list = []
    val_list = []

    for pid, seqs in groups.items():
        if pid in val_pids:
            val_list.extend(seqs)
        else:
            train_list.extend(seqs)

    print(f"[INFO] Persons train: {sorted(list(train_pids))}")
    print(f"[INFO] Persons val  : {sorted(list(val_pids))}")
    print(f"[INFO] Train sequences: {len(train_list)}, Val sequences: {len(val_list)}")

    # ====== DATASET ======
    train_ds = SeqImageDataset(train_list, img_size=IMG_SIZE, train=True)
    val_ds   = SeqImageDataset(val_list, img_size=IMG_SIZE, train=False)

    # ====== WEIGHTED SAMPLER (chống lệch class) ======
    if len(train_list) > 0:
        labels_train = [label for _, label in train_list]
        num_classes = len(set(labels_train))
        class_counts = np.bincount(labels_train, minlength=num_classes)
        class_counts = class_counts + 1e-6  # tránh chia 0 nếu class vắng

        class_weights = 1.0 / class_counts
        sample_weights = [class_weights[label] for label in labels_train]
        sample_weights = torch.DoubleTensor(sample_weights)

        train_sampler = WeightedRandomSampler(
            sample_weights,
            num_samples=len(sample_weights),
            replacement=True,
        )

        print("[INFO] Use WeightedRandomSampler for training.")
    else:
        train_sampler = None
        print("[WARN] train_list rỗng!")

    # ====== DATALOADER ======
    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )

    # ====== MODEL, LOSS, OPTIM ======
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Using device: {device}")

    model = CNNLSTMStreaming(
        num_classes=2,
        cnn_embed_dim=128,
        lstm_hidden_dim=128,
        lstm_num_layers=1,
        bidirectional=False,
        pretrained_backbone=True,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY,
    )

    best_val_acc = 0.0
    epochs_no_improve = 0

    for epoch in range(1, NUM_EPOCHS + 1):
        print(f"\n========== Epoch {epoch}/{NUM_EPOCHS} ==========")

        train_loss, train_acc = train_epoch(
            model, train_loader, device, criterion, optimizer
        )
        val_loss, val_acc = eval_epoch(
            model, val_loader, device, criterion
        )

        print(
            f"Epoch {epoch}: "
            f"train_loss={train_loss:.4f}, train_acc={train_acc:.4f}, "
            f"val_loss={val_loss:.4f}, val_acc={val_acc:.4f}"
        )

        # Lưu best model theo val_acc
        if val_acc > best_val_acc + 1e-4:
            best_val_acc = val_acc
            epochs_no_improve = 0
            torch.save(model.state_dict(), SAVE_PATH)
            print(f"[INFO] Saved BEST model to {SAVE_PATH}")
        else:
            epochs_no_improve += 1
            print(f"[INFO] No improvement for {epochs_no_improve} epoch(s).")

        # Early stopping đơn giản
        if epochs_no_improve >= PATIENCE:
            print(f"[INFO] Early stopping triggered (patience={PATIENCE}).")
            break

    print(f"[DONE] Training finished. Best val_acc = {best_val_acc:.4f}")


if __name__ == "__main__":
    main()
