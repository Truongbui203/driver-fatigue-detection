import cv2
import matplotlib.pyplot as plt
import numpy as np
from torchvision import transforms

# ===== CHỌN 1 ẢNH GỐC BẤT KỲ =====
IMG_PATH = r"D:\BCTN\DMS_DriverFatigue\images\Drowsy\001_glasses_sleepyCombination_599_drowsy.jpg"

img_bgr = cv2.imread(IMG_PATH)
img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

# ===== 1. ẢNH GỐC =====
img_original = img_rgb.copy()

# ===== 2. RESIZE =====
IMG_SIZE = 128
img_resize = cv2.resize(img_rgb, (IMG_SIZE, IMG_SIZE))

# ===== 3. NORMALIZE (ImageNet) =====
img_norm = img_resize.astype(np.float32) / 255.0
img_norm = (img_norm - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]

# để hiển thị, normalize ngược lại về [0,1]
img_norm_display = (img_norm - img_norm.min()) / (img_norm.max() - img_norm.min())

# ===== 4. AUGMENTATION =====
augment = transforms.Compose([
    transforms.ToPILImage(),
    transforms.RandomHorizontalFlip(p=1.0),
    transforms.ColorJitter(brightness=0.4, contrast=0.4),
    transforms.ToTensor()
])

img_aug = augment(img_resize)
img_aug = img_aug.permute(1, 2, 0).numpy()

# ===== VẼ SO SÁNH =====
plt.figure(figsize=(10, 4))

plt.subplot(1, 4, 1)
plt.imshow(img_original)
plt.title("Ảnh gốc")
plt.axis("off")

plt.subplot(1, 4, 2)
plt.imshow(img_resize)
plt.title("Resize 128×128")
plt.axis("off")

plt.subplot(1, 4, 3)
plt.imshow(img_norm_display)
plt.title("Normalize")
plt.axis("off")

plt.subplot(1, 4, 4)
plt.imshow(img_aug)
plt.title("Augmentation")
plt.axis("off")

plt.tight_layout()
plt.savefig("preprocessing_example.png", dpi=300)
plt.show()
