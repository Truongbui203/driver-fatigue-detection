import os
import cv2
import torch
from torch.utils.data import Dataset
import numpy as np
import random

from wavelet_features import extract_wavelet_features


class DrowsyHybridDataset(Dataset):
    def __init__(self, root_dir, img_size=64, is_train=True):
        """
        root_dir: thư mục chứa Drowsy / Non Drowsy
        is_train: True -> bật augmentation, False -> chỉ resize
        """
        self.img_size = img_size
        self.is_train = is_train
        self.samples = []

        self.classes = ["Drowsy", "Non Drowsy"]
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}

        for cls in self.classes:
            cls_dir = os.path.join(root_dir, cls)
            if not os.path.isdir(cls_dir):
                print(f"Warning: folder not found: {cls_dir}")
                continue

            for name in os.listdir(cls_dir):
                if name.lower().endswith((".png", ".jpg", ".jpeg")):
                    self.samples.append(
                        (os.path.join(cls_dir, name), self.class_to_idx[cls])
                    )

        print(f"{'Train' if self.is_train else 'Val'} dataset loaded:",
              len(self.samples), "samples")

    def __len__(self):
        return len(self.samples)

    def _augment(self, img_bgr):
        """
        Một số augment đơn giản cho ảnh mặt/mắt:
        - lật ngang
        - thay đổi sáng/tương phản
        - xoay nhẹ
        """
        # flip ngang
        if random.random() < 0.5:
            img_bgr = cv2.flip(img_bgr, 1)

        # thay đổi sáng / tương phản
        if random.random() < 0.5:
            alpha = 0.8 + 0.4 * random.random()   # [0.8, 1.2]
            beta = random.randint(-20, 20)        # [-20, 20]
            img_bgr = cv2.convertScaleAbs(img_bgr, alpha=alpha, beta=beta)

        # xoay nhẹ [-10, 10] độ
        if random.random() < 0.3:
            h, w = img_bgr.shape[:2]
            angle = random.uniform(-10, 10)
            M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1.0)
            img_bgr = cv2.warpAffine(img_bgr, M, (w, h),
                                     flags=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_REFLECT_101)
        return img_bgr

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        img_bgr = cv2.imread(img_path)
        if img_bgr is None:
            raise RuntimeError(f"Không đọc được ảnh: {img_path}")

        # resize trước để wavelet/sau xử lý đồng nhất
        img_bgr = cv2.resize(img_bgr, (self.img_size, self.img_size))

        # AUGMENT CHỈ CHO TẬP TRAIN
        if self.is_train:
            img_bgr = self._augment(img_bgr)

        # CNN input (RGB, 0–1)
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img_rgb = img_rgb.astype("float32") / 255.0
        img_tensor = torch.from_numpy(img_rgb).permute(2, 0, 1)

        # Wavelet input (gray)
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        wavelet = extract_wavelet_features(gray)
        wavelet_tensor = torch.from_numpy(wavelet)

        label_tensor = torch.tensor(label, dtype=torch.long)
        return img_tensor, wavelet_tensor, label_tensor
