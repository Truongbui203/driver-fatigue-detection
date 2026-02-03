import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
import numpy as np

from dataset_hybrid import DrowsyHybridDataset
from model_hybrid_cnn_wavelet import HybridCNNWavelet


def main():
    DATA_DIR = r"D:\BCTN\DMS_DriverFatigue\data"

    if torch.cuda.is_available():
        device = torch.device("cuda:0")
        print("🚀 Using GPU:", torch.cuda.get_device_name(0))
    else:
        device = torch.device("cpu")
        print("⚠ CUDA not available → using CPU")

    # ====== TẠO DATASET GỐC (chỉ để lấy danh sách mẫu) ======
    base_ds = DrowsyHybridDataset(DATA_DIR, img_size=64, is_train=False)
    n_total = len(base_ds)
    print("Total samples:", n_total)

    # ====== TẠO INDEX TRAIN / VAL ======
    idxs = np.arange(n_total)
    np.random.seed(42)
    np.random.shuffle(idxs)

    val_ratio = 0.2
    n_val = int(val_ratio * n_total)
    val_idxs = idxs[:n_val]
    train_idxs = idxs[n_val:]

    # ====== TẠO 2 DATASET RIÊNG BIỆT ======
    train_full = DrowsyHybridDataset(DATA_DIR, img_size=64, is_train=True)
    val_full   = DrowsyHybridDataset(DATA_DIR, img_size=64, is_train=False)

    train_ds = Subset(train_full, train_idxs)
    val_ds   = Subset(val_full, val_idxs)

    print("Train size:", len(train_ds), " | Val size:", len(val_ds))

    use_pin_memory = (device.type == "cuda")

    train_loader = DataLoader(
        train_ds,
        batch_size=64,
        shuffle=True,
        num_workers=4,
        pin_memory=use_pin_memory
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=64,
        shuffle=False,
        num_workers=4,
        pin_memory=use_pin_memory
    )

    # ====== CLASS WEIGHTS ======
    labels = [lbl for _, _, lbl in base_ds]
    counts = torch.bincount(torch.tensor(labels))
    print("Class counts:", counts.tolist())

    weights = 1.0 / counts.float()
    weights = weights / weights.sum() * 2
    print("Class weights:", weights.tolist())

    # ====== MODEL / LOSS / OPTIM ======
    model = HybridCNNWavelet().to(device)
    criterion = nn.CrossEntropyLoss(weight=weights.to(device))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    best_acc = 0.0

    for epoch in range(25):  # cho train thêm chút
        model.train()
        correct, total, loss_sum = 0, 0, 0.0

        for img, wave, lbl in train_loader:
            img = img.to(device, non_blocking=True)
            wave = wave.to(device, non_blocking=True)
            lbl = lbl.to(device, non_blocking=True)

            optimizer.zero_grad()
            out = model(img, wave)
            loss = criterion(out, lbl)
            loss.backward()
            optimizer.step()

            loss_sum += loss.item() * img.size(0)
            correct += out.argmax(1).eq(lbl).sum().item()
            total += lbl.size(0)

        train_acc = correct / total

        # ====== VALIDATION ======
        model.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for img, wave, lbl in val_loader:
                img = img.to(device, non_blocking=True)
                wave = wave.to(device, non_blocking=True)
                lbl = lbl.to(device, non_blocking=True)

                out = model(img, wave)
                preds = out.argmax(1)
                val_correct += preds.eq(lbl).sum().item()
                val_total += lbl.size(0)

        val_acc = val_correct / val_total
        print(f"Epoch {epoch+1:02d} | Train Acc: {train_acc:.3f} | Val Acc: {val_acc:.3f}")

        if val_acc > best_acc:
            best_acc = val_acc
            os.makedirs("../models", exist_ok=True)
            torch.save(model.state_dict(), "../models/hybrid_best_aug.pth")
            print("   💾 Saved best model!")

    print("\n✅ Training done. Best Val Acc =", best_acc)


if __name__ == "__main__":
    main()
