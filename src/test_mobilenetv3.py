import torch
import torch.nn as nn
import cv2
import numpy as np
import os
import random
from model_mobilenetv3 import create_mobilenet_v3

# ===========================
# HÀM LOAD MODEL
# ===========================
def load_model(weight_path, device):
    model = create_mobilenet_v3(num_classes=2, pretrained=False)
    model.load_state_dict(torch.load(weight_path, map_location=device))
    model.to(device)
    model.eval()
    return model

# ===========================
# TIỀN XỬ LÝ ẢNH
# ===========================
def preprocess(img, img_size=160):
    img = cv2.resize(img, (img_size, img_size))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0

    img = torch.from_numpy(img).permute(2,0,1)

    mean = torch.tensor([0.485, 0.456, 0.406]).view(3,1,1)
    std  = torch.tensor([0.229, 0.224, 0.225]).view(3,1,1)
    img = (img - mean) / std

    return img.unsqueeze(0)

# ===========================
# DỰ ĐOÁN + HIỂN THỊ ẢNH
# ===========================
def predict_image(model, img_path, device):
    img = cv2.imread(img_path)
    if img is None:
        print("❌ Không đọc được ảnh:", img_path)
        return

    x = preprocess(img).to(device)

    with torch.no_grad():
        outputs = model(x)
        probs = torch.softmax(outputs, dim=1)
        cls = probs.argmax().item()

    label = "Drowsy (Buồn ngủ)" if cls == 0 else "Non-Drowsy (Tỉnh táo)"
    prob = probs[0][cls].item()

    print(f"\nẢnh: {img_path}")
    print(f"➡ Kết quả: {label}")
    print(f"➡ Probabilities: {probs.cpu().numpy()}")

    shown_img = img.copy()
    cv2.putText(shown_img, f"{label} ({prob:.2f})",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                0.9, (0,255,0) if cls==1 else (0,0,255), 2)

    cv2.imshow("Prediction (Random Image)", shown_img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

# ===========================
# RANDOM TỪ 2 FOLDER
# ===========================
def get_random_image(folders):
    exts = (".jpg", ".png", ".jpeg", ".bmp")
    all_files = []

    # gom file từ nhiều thư mục
    for folder in folders:
        if not os.path.isdir(folder):
            continue
        files = [
            os.path.join(folder, f)
            for f in os.listdir(folder)
            if f.lower().endswith(exts)
        ]
        all_files.extend(files)

    if not all_files:
        print("❌ Không tìm thấy ảnh trong các thư mục:", folders)
        return None

    return random.choice(all_files)

# ===========================
# MAIN
# ===========================
if __name__ == "__main__":
    WEIGHT = r"D:\BCTN\DMS_DriverFatigue\models\hybrid_best_aug.pth"

    FOLDERS = [
        r"D:\BCTN\DMS_DriverFatigue\data\Drowsy",
        r"D:\BCTN\DMS_DriverFatigue\data\Non Drowsy"
    ]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    model = load_model(WEIGHT, device)

    img_path = get_random_image(FOLDERS)
    if img_path:
        predict_image(model, img_path, device)
