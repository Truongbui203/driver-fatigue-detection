# test_cnn_lstm_stream.py
import os
import cv2
import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from tqdm import tqdm

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_curve,
    auc,
)

import matplotlib.pyplot as plt

from model_cnn_lstm import CNNLSTMStreaming
from collections import defaultdict

ROOTS_TEST = [
    r"D:\BCTN\DMS_DriverFatigue\images2",
]

CLASS_MAP = {
    "Non Drowsy": 0,
    "Drowsy": 1,
}

IMG_SIZE = 128
SEQ_LEN = 16
STEP = 4
BATCH_SIZE = 32
NUM_WORKERS = 4

MODEL_PATH = r"D:\BCTN\DMS_DriverFatigue\models\cnn_lstm_stream.pth"
# =====================================


def get_person_id(path: str) -> str:
    """
    Lấy mã người/clip từ tên file.

    - images/:  001_glasses_sleepyCombination_599_drowsy.jpg -> '001'
    - images2/: A0001.png, a0001.png -> 'A'
    """
    name = os.path.basename(path)
    name_noext = os.path.splitext(name)[0]

    # 001_glasses_sleepy...
    if '_' in name_noext and name_noext[0].isdigit():
        return name_noext.split('_')[0]

    # A0001 / a0001 -> lấy phần chữ cái đầu
    i = 0
    while i < len(name_noext) and name_noext[i].isalpha():
        i += 1
    pid = name_noext[:i] if i > 0 else name_noext

    return pid.upper()


def build_sequence_list_for_test():
    """
    Trả về seq_list = list[(seq_paths, label)] cho tập test.
    (Không cần chia train/val nữa)
    Đồng thời in thông tin theo person/clip để tham khảo.
    """
    groups = defaultdict(list)

    for root in ROOTS_TEST:
        for cls_name, label in CLASS_MAP.items():
            folder = os.path.join(root, cls_name)
            if not os.path.isdir(folder):
                print(f"[WARN] Folder not found (test): {folder}")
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
                pid = get_person_id(seq[0])
                groups[pid].append((seq, label))

    total_seqs = sum(len(v) for v in groups.values())
    print(f"[TEST] Total persons/clips (test): {len(groups)}")
    print(f"[TEST] Total sequences (test): {total_seqs}")

    # flatten
    all_seqs = []
    for pid, seqs in groups.items():
        all_seqs.extend(seqs)

    return all_seqs


class SeqImageDatasetTest(Dataset):
    def __init__(self, seq_list, img_size=128):
        self.seq_list = seq_list
        self.img_size = img_size

        self.aug = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((img_size, img_size)),
        ])

    def __len__(self):
        return len(self.seq_list)

    def _load_img(self, path):
        img = cv2.imread(path)
        if img is None:
            img = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (self.img_size, self.img_size))
        img = self.aug(img)
        img = np.array(img).astype(np.float32) / 255.0
        img = np.transpose(img, (2, 0, 1))
        return img

    def __getitem__(self, idx):
        seq_paths, label = self.seq_list[idx]
        frames = [self._load_img(p) for p in seq_paths]
        frames = np.stack(frames, axis=0)  # (T,3,H,W)
        frames = torch.from_numpy(frames)
        label = torch.tensor(label, dtype=torch.long)
        return frames, label


def main():
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    # ===== LOAD TEST SEQUENCES =====
    seq_list = build_sequence_list_for_test()
    if len(seq_list) == 0:
        print("[ERROR] Không tìm thấy sequence nào trong ROOTS_TEST.")
        return

    test_ds = SeqImageDatasetTest(seq_list, img_size=IMG_SIZE)
    test_loader = DataLoader(
        test_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Using device: {device}")

    # ===== LOAD MODEL =====
    model = CNNLSTMStreaming(
        num_classes=2,
        cnn_embed_dim=128,
        lstm_hidden_dim=128,
        lstm_num_layers=1,
        bidirectional=False,
        pretrained_backbone=True,
    ).to(device)

    ckpt = torch.load(MODEL_PATH, map_location=device)
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        state_dict = ckpt["state_dict"]
    elif isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        state_dict = ckpt["model_state_dict"]
    else:
        state_dict = ckpt

    model.load_state_dict(state_dict, strict=False)
    model.eval()
    print(f"[INFO] Loaded model from {MODEL_PATH}")

    # ===== EVALUATE =====
    all_preds = []
    all_labels = []
    all_probs = []   # lưu xác suất lớp Drowsy

    with torch.no_grad():
        pbar = tqdm(test_loader, desc="Testing", ncols=100)
        for x_seq, y in pbar:
            x_seq = x_seq.to(device)
            y = y.to(device)

            logits = model(x_seq)   # (B,2) hoặc (B,T,2)
            if logits.dim() == 3:
                # nếu model trả (B,T,C) -> lấy frame cuối
                logits = logits[:, -1, :]

            probs = torch.softmax(logits, dim=1)   # (B,2)
            preds = torch.argmax(probs, dim=1)

            all_preds.append(preds.cpu().numpy())
            all_labels.append(y.cpu().numpy())
            all_probs.append(probs[:, 1].cpu().numpy())  # prob lớp Drowsy

    all_preds = np.concatenate(all_preds)
    all_labels = np.concatenate(all_labels)
    all_probs = np.concatenate(all_probs)

    # ===== METRICS CƠ BẢN =====
    acc = accuracy_score(all_labels, all_preds)
    print("\n========== TEST RESULT ==========")
    print(f"Test accuracy (per sequence) = {acc:.4f}")

    cm = confusion_matrix(all_labels, all_preds)
    print("\nConfusion matrix (rows = true, cols = pred):")
    print(cm)

    target_names = ["Non Drowsy", "Drowsy"]
    print("\nClassification report:")
    print(classification_report(all_labels, all_preds, target_names=target_names))

    # ===== PRECISION / RECALL / F1 CHO LỚP DROWSY =====
    prec = precision_score(all_labels, all_preds, pos_label=1)
    rec = recall_score(all_labels, all_preds, pos_label=1)
    f1 = f1_score(all_labels, all_preds, pos_label=1)

    print("\nCác chỉ số đánh giá cho lớp 'Drowsy':")
    print(f"  Precision = {prec:.4f}")
    print(f"  Recall    = {rec:.4f}")
    print(f"  F1-score  = {f1:.4f}")

    # ===== VẼ CONFUSION MATRIX (HÌNH 4.1) =====
    classes = ["Non Drowsy", "Drowsy"]

    fig, ax = plt.subplots(figsize=(4, 4))
    im = ax.imshow(cm, interpolation="nearest")
    ax.set_title("Confusion Matrix")
    fig.colorbar(im, ax=ax)

    tick_marks = np.arange(len(classes))
    ax.set_xticks(tick_marks)
    ax.set_yticks(tick_marks)
    ax.set_xticklabels(classes, rotation=45, ha="right")
    ax.set_yticklabels(classes)

    # Ghi số lên từng ô
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
            )

    ax.set_ylabel("True label")
    ax.set_xlabel("Predicted label")
    fig.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=300)
    # plt.show()

    # ===== VẼ BIỂU ĐỒ CỘT METRICS (HÌNH 4.2) =====
    metrics = ["Accuracy", "Precision", "Recall", "F1-score"]
    values = [acc, prec, rec, f1]

    fig2, ax2 = plt.subplots(figsize=(5, 4))
    ax2.bar(metrics, values)
    for i, v in enumerate(values):
        ax2.text(i, v + 0.02, f"{v:.2f}", ha="center")

    ax2.set_ylim(0, 1.05)
    ax2.set_ylabel("Score")
    ax2.set_title("Performance metrics of CNN-LSTM")
    fig2.tight_layout()
    plt.savefig("metrics_bar.png", dpi=300)
    # plt.show()

    # ===== VẼ ROC CURVE CHO LỚP DROWSY (HÌNH 4.x) =====
    fpr, tpr, thresholds = roc_curve(all_labels, all_probs)
    roc_auc = auc(fpr, tpr)

    fig3, ax3 = plt.subplots(figsize=(5, 5))
    ax3.plot(fpr, tpr, label=f"ROC curve (AUC = {roc_auc:.3f})")
    ax3.plot([0, 1], [0, 1], linestyle="--", color="gray")

    ax3.set_xlabel("False Positive Rate")
    ax3.set_ylabel("True Positive Rate")
    ax3.set_title("ROC Curve for Drowsy class")
    ax3.legend(loc="lower right")
    fig3.tight_layout()
    plt.savefig("roc_curve_drowsy.png", dpi=300)
    # plt.show()


if __name__ == "__main__":
    main()
