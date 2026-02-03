import os
import cv2
import torch

from model_hybrid_cnn_wavelet import HybridCNNWavelet
from wavelet_features import extract_wavelet_features

IMG_SIZE = 64

def load_model(device):
    ckpt = os.path.join("..", "models", "hybrid_best.pth")
    model = HybridCNNWavelet(wavelet_dim=20, num_classes=2, img_size=IMG_SIZE)
    state = torch.load(ckpt, map_location=device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model

def predict_img(img_path, model, device):
    img_bgr = cv2.imread(img_path)
    if img_bgr is None:
        raise RuntimeError(f"Không đọc được ảnh: {img_path}")

    img_bgr = cv2.resize(img_bgr, (IMG_SIZE, IMG_SIZE))
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype("float32") / 255.0
    img_tensor = torch.from_numpy(img_rgb).permute(2,0,1).unsqueeze(0).to(device)

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    wfeat = extract_wavelet_features(gray)
    w_tensor = torch.from_numpy(wfeat).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(img_tensor, w_tensor)
        probs = torch.softmax(logits, dim=1)[0]
        p_drowsy = float(probs[0].cpu().item())
        p_nond = float(probs[1].cpu().item())
    return p_drowsy, p_nond

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(device)

    # ĐỔI đường dẫn này sang 1 ảnh thật trong bộ data của bạn
    test_img = r"D:\BCTN\DMS_DriverFatigue\data\Drowsy\A0001.png"

    p_d, p_n = predict_img(test_img, model, device)
    print("Ảnh:", test_img)
    print(f"P(Drowsy) = {p_d:.3f}  |  P(Non-drowsy) = {p_n:.3f}")
