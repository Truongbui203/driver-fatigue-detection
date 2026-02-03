# src/train_cnn_lstm_seq.py
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

from dataset_seq import DrowsinessSeqDataset
from model_cnn_lstm import CNNLSTMStreaming

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def train():
    root1 = r"D:\BCTN\DMS_DriverFatigue\images"
    root2 = r"D:\BCTN\DMS_DriverFatigue\images2"

    dataset = DrowsinessSeqDataset(
        root_dirs=[root1, root2],
        seq_len=30,       # ~1 giây nếu 30fps
        img_size=128,
    )

    # chia train / val 80 / 20
    n_total = len(dataset)
    n_train = int(0.8 * n_total)
    n_val = n_total - n_train
    train_ds, val_ds = random_split(dataset, [n_train, n_val])

    train_loader = DataLoader(train_ds, batch_size=4,
                              shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=4,
                            shuffle=False, num_workers=4, pin_memory=True)

    model = CNNLSTMStreaming(
        num_classes=2,
        lstm_hidden=256,
        lstm_layers=1,
        pretrained_backbone=True,
    ).to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    best_val_acc = 0.0
    save_path = r"D:\BCTN\DMS_DriverFatigue\models\cnn_lstm_seq.pth"

    for epoch in range(15):  # chỉnh thêm nếu muốn
        # -------- TRAIN --------
        model.train()
        total_loss = 0.0
        total = 0
        correct = 0

        for x, y in tqdm(train_loader, desc=f"Epoch {epoch+1} [train]"):
            # x: (B,T,3,H,W)
            B, T, C, H, W = x.shape
            x = x.to(DEVICE)
            y = y.to(DEVICE)

            # chuyển thành (T,B,3,H,W) để dùng forward_step theo thời gian
            x = x.permute(1, 0, 2, 3, 4)
            hidden = None

            for t in range(T):
                logits_t, hidden = model.forward_step(x[t], hidden)

            logits = logits_t        # output timestep cuối
            loss = criterion(logits, y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * B
            total += B
            preds = torch.argmax(logits, dim=1)
            correct += (preds == y).sum().item()

        train_loss = total_loss / total
        train_acc = correct / total

        # -------- VALIDATION --------
        model.eval()
        v_total = 0
        v_correct = 0
        with torch.no_grad():
            for x, y in tqdm(val_loader, desc=f"Epoch {epoch+1} [val]"):
                B, T, C, H, W = x.shape
                x = x.to(DEVICE)
                y = y.to(DEVICE)
                x = x.permute(1, 0, 2, 3, 4)

                hidden = None
                for t in range(T):
                    logits_t, hidden = model.forward_step(x[t], hidden)

                logits = logits_t
                preds = torch.argmax(logits, dim=1)
                v_total += B
                v_correct += (preds == y).sum().item()

        val_acc = v_correct / v_total
        print(f"Epoch {epoch+1}: "
              f"train_loss={train_loss:.4f}, train_acc={train_acc:.4f}, "
              f"val_acc={val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), save_path)
            print(f"[INFO] Saved best model to {save_path}")

    print(f"[DONE] Best val_acc = {best_val_acc:.4f}")


if __name__ == "__main__":
    train()
