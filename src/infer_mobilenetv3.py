import torch
import cv2
import numpy as np
import os
import random

from model_mobilenetv3 import create_mobilenet_v3

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

def preprocess(img, size=160):
    img = cv2.resize(img, (size, size))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32)/255.0
    img = (img - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(img).permute(2,0,1).unsqueeze(0)

def pick_random_image(data_root):
    exts = (".jpg", ".jpeg", ".png")
    all_images = []

    for cls in ["Drowsy", "Non Drowsy"]:
        cls_dir = os.path.join(data_root, cls)
        for f in os.listdir(cls_dir):
            if f.lower().endswith(exts):
                all_images.append(os.path.join(cls_dir, f))

    if len(all_images) == 0:
        raise RuntimeError("❌ Không tìm thấy ảnh nào trong dataset!")

    return random.choice(all_images)

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load model
    model = create_mobilenet_v3(num_classes=2)
    state = torch.load("../models/mnetv3_best.pth", map_location=device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()

    # Random image from dataset
    DATA_ROOT = r"D:\BCTN\DMS_DriverFatigue\data"
    IMG_PATH = pick_random_image(DATA_ROOT)

    print("🎯 Chọn ngẫu nhiên ảnh:", IMG_PATH)

    img = cv2.imread(IMG_PATH)
    if img is None:
        raise RuntimeError("❌ Không đọc được ảnh!")

    x = preprocess(img).to(device)

    # Predict
    with torch.no_grad():
        y = torch.softmax(model(x), dim=1)[0]
        p_drowsy = float(y[0])
        p_normal = float(y[1])

    print("\n====== KẾT QUẢ ======")
    print(f"P(Drowsy)     = {p_drowsy:.4f}")
    print(f"P(Non-drowsy) = {p_normal:.4f}")

if __name__ == "__main__":
    main()
