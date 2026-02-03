# src/dataset_seq.py
import os
import cv2
import torch
from torch.utils.data import Dataset

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp")


class DrowsinessSeqDataset(Dataset):
    """
    Tạo chuỗi frame từ 2 bộ:
      - <root1>/Drowsy, <root1>/Non Drowsy
      - <root2>/Drowsy, <root2>/Non Drowsy
    Seq = các ảnh liên tiếp sau khi sort theo tên file.
    """

    def __init__(self,
                 root_dirs,
                 seq_len=30,
                 img_size=128):
        """
        root_dirs: list các folder gốc, ví dụ:
            [
              r"D:\BCTN\DMS_DriverFatigue\images",
              r"D:\BCTN\DMS_DriverFatigue\images2",
            ]
        """
        self.seq_len = seq_len
        self.img_size = img_size
        self.samples = []  # list[(list[path], label)]

        for root in root_dirs:
            self._add_sequences_from_folder(os.path.join(root, "Non Drowsy"),
                                            label=0)
            self._add_sequences_from_folder(os.path.join(root, "Drowsy"),
                                            label=1)

        print(f"[INFO] Total sequence samples: {len(self.samples)}")

    def _add_sequences_from_folder(self, folder, label):
        if not os.path.isdir(folder):
            print(f"[WARN] Folder not found: {folder}")
            return

        files = [f for f in os.listdir(folder)
                 if f.lower().endswith(IMG_EXTS)]
        files.sort()

        if len(files) < self.seq_len:
            print(f"[WARN] {folder} chỉ có {len(files)} ảnh (< seq_len), bỏ qua.")
            return

        full_paths = [os.path.join(folder, f) for f in files]

        # sliding window
        for i in range(0, len(full_paths) - self.seq_len + 1):
            seq_paths = full_paths[i:i+self.seq_len]
            self.samples.append((seq_paths, label))

    def __len__(self):
        return len(self.samples)

    def _read_img(self, path):
        img = cv2.imread(path)
        if img is None:
            raise ValueError(f"Không đọc được ảnh: {path}")
        img = cv2.resize(img, (self.img_size, self.img_size))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = img.astype("float32") / 255.0
        return torch.from_numpy(img).permute(2,0,1)  # (3,H,W)

    def __getitem__(self, idx):
        paths, label = self.samples[idx]
        imgs = [self._read_img(p) for p in paths]
        x = torch.stack(imgs, dim=0)        # (T,3,H,W)
        y = torch.tensor(label, dtype=torch.long)
        return x, y
