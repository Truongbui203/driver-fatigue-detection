# dataset_mnet.py
import os
import cv2
import torch
from torch.utils.data import Dataset
import numpy as np
import random

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

class DrowsyFaceDataset(Dataset):
    def __init__(self, root_dir, img_size=160, is_train=True):
        self.root_dir = root_dir
        self.img_size = img_size
        self.is_train = is_train

        self.classes = ["Drowsy", "Non Drowsy"]
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}

        self.samples = []
        for cls in self.classes:
            cls_dir = os.path.join(root_dir, cls)
            if not os.path.isdir(cls_dir):
                print("Warning: missing folder:", cls_dir)
                continue
            for name in os.listdir(cls_dir):
                if name.lower().endswith((".png", ".jpg", ".jpeg")):
                    self.samples.append((os.path.join(cls_dir, name),
                                         self.class_to_idx[cls]))
        print(f"{'Train' if is_train else 'Val'} dataset loaded: {len(self.samples)} samples")

    def __len__(self):
        return len(self.samples)

    def _augment(self, img):
        # lật ngang
        if random.random() < 0.5:
            img = cv2.flip(img, 1)
        # thay đổi sáng/tương phản
        if random.random() < 0.5:
            alpha = 0.8 + 0.4 * random.random()   # [0.8,1.2]
            beta = random.randint(-25, 25)        # [-25,25]
            img = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)
        # xoay nhẹ
        if random.random() < 0.3:
            h, w = img.shape[:2]
            angle = random.uniform(-10, 10)
            M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1.0)
            img = cv2.warpAffine(img, M, (w, h),
                                 flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_REFLECT_101)
        return img

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        img = cv2.imread(img_path)
        if img is None:
            raise RuntimeError(f"Không đọc được ảnh: {img_path}")

        img = cv2.resize(img, (self.img_size, self.img_size))

        if self.is_train:
            img = self._augment(img)

        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        # chuẩn hóa ImageNet
        img_rgb = (img_rgb - IMAGENET_MEAN) / IMAGENET_STD
        img_tensor = torch.from_numpy(img_rgb).permute(2, 0, 1)  # (3,H,W)

        label_tensor = torch.tensor(label, dtype=torch.long)
        return img_tensor, label_tensor
