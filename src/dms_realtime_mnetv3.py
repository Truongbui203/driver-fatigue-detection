# dms_realtime_mnetv3_calib.py
# Realtime Driver Drowsiness Detection:
# - MediaPipe FaceMesh (EAR / MAR / mất mặt)
# - MobileNetV3 (mnetv3_best.pth bạn đã train)
# - Calibration 5–8 giây khi tỉnh táo
# - Smoothing + kết hợp nhiều tín hiệu để giảm nhảy loạn

import cv2
import time
import math
import argparse
from collections import deque

import numpy as np
import torch
import torch.nn.functional as F
import mediapipe as mp

from model_mobilenetv3 import create_mobilenet_v3


# ===== Beep =====
try:
    import winsound
    HAVE_WINSOUND = True
except Exception:
    HAVE_WINSOUND = False


def beep(freq=1500, dur_ms=350):
    if HAVE_WINSOUND:
        try:
            winsound.Beep(int(freq), int(dur_ms))
        except Exception:
            pass


# ===== Landmarks cho EAR / MAR =====
LEFT_EYE  = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]
MOUTH     = [13, 14, 308, 78]


def dist(a, b):
    return np.linalg.norm(a - b)


def calc_EAR(pts):
    A = dist(pts[1], pts[5])
    B = dist(pts[2], pts[4])
    C = dist(pts[0], pts[3]) + 1e-6
    return (A + B) / (2.0 * C)


def calc_MAR(pts):
    num = dist(pts[1], pts[0])
    den = dist(pts[2], pts[3]) + 1e-6
    return num / den


# ===== Tiền xử lý ảnh cho MobileNetV3 =====
def preprocess_face(frame, img_size=160):
    """
    frame: BGR full frame hoặc vùng mặt crop
    Trả về: tensor [1,3,H,W] đã normalize theo ImageNet
    """
    img = cv2.resize(frame, (img_size, img_size))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    mean = np.array([0.485, 0.456, 0.406])
    std  = np.array([0.229, 0.224, 0.225])
    img = (img - mean) / std

    img = img.transpose(2, 0, 1)          # HWC -> CHW
    tensor = torch.from_numpy(img).unsqueeze(0)  # [1,3,H,W]
    return tensor


# ===== Load model =====
def load_model(model_path, device):
    model = create_mobilenet_v3(num_classes=2, pretrained=False)
    state = torch.load(model_path, map_location=device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


# ===== Calibration =====
def run_calibration(cap, model, device, face_mesh, sec=6):
    """
    Quay ~sec giây khi bạn HOÀN TOÀN TỈNH TÁO.
    Trả về: ngưỡng EAR_THR, MAR_THR, PROB_THR
    """
    print("=== CALIBRATION: nhìn thẳng, mở mắt bình thường, KHÔNG buồn ngủ ===")
    time.sleep(1)

    ear_list = []
    mar_list = []
    prob_list = []

    start = time.time()
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = face_mesh.process(rgb)

        if res.multi_face_landmarks:
            lm = res.multi_face_landmarks[0].landmark
            pts = np.array([[p.x * w, p.y * h] for p in lm])

            left  = pts[LEFT_EYE]
            right = pts[RIGHT_EYE]
            mouth = pts[MOUTH]

            ear = (calc_EAR(left) + calc_EAR(right)) / 2.0
            mar = calc_MAR(mouth)

            # model prob drowsy
            face_tensor = preprocess_face(frame).to(device)
            with torch.no_grad():
                out = model(face_tensor)
                p_drowsy = F.softmax(out, dim=1)[0, 0].item()

            ear_list.append(ear)
            mar_list.append(mar)
            prob_list.append(p_drowsy)

            cv2.putText(frame, "CALIBRATING...", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
        else:
            cv2.putText(frame, "FACE LOST in CALIB!", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)

        cv2.imshow("DMS", frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break

        if time.time() - start > sec:
            break

    if len(ear_list) < 30:
        print("⚠ Calibration chưa đủ frame, dùng ngưỡng mặc định.")
        EAR_THR = 0.22
        MAR_THR = 0.60
        PROB_THR = 0.60
    else:
        ear_arr = np.array(ear_list)
        mar_arr = np.array(mar_list)
        prob_arr = np.array(prob_list)

        ear_mean = ear_arr.mean()
        mar_mean = mar_arr.mean()
        prob_mean = prob_arr.mean()

        # Ngưỡng cá nhân hoá
        EAR_THR = ear_mean * 0.78      # thấp hơn mean 1 chút
        MAR_THR = mar_mean * 1.35      # cao hơn mean
        PROB_THR = max(0.55, prob_mean + 0.25)

        print(f"[CALIB] EAR_mean={ear_mean:.3f} -> EAR_THR={EAR_THR:.3f}")
        print(f"[CALIB] MAR_mean={mar_mean:.3f} -> MAR_THR={MAR_THR:.3f}")
        print(f"[CALIB] prob_mean={prob_mean:.3f} -> PROB_THR={PROB_THR:.3f}")

    return EAR_THR, MAR_THR, PROB_THR


# ===== MAIN LOOP =====
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cam", type=int, default=0)
    parser.add_argument("--model_path", type=str,
                        default=r"..\models\mnetv3_best.pth")
    parser.add_argument("--no_calib", action="store_true",
                        help="Bỏ qua calibration, dùng ngưỡng default")
    args = parser.parse_args()

    # Thiết bị
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # Load model
    model = load_model(args.model_path, device)
    print("Loaded model from:", args.model_path)

    # Camera
    cap = cv2.VideoCapture(args.cam)
    if not cap.isOpened():
        print("Không mở được camera")
        return

    # FaceMesh
    mp_face = mp.solutions.face_mesh
    face_mesh = mp_face.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

    # ==== Calibration ====
    if args.no_calib:
        EAR_THR, MAR_THR, PROB_THR = 0.22, 0.60, 0.60
    else:
        EAR_THR, MAR_THR, PROB_THR = run_calibration(
            cap, model, device, face_mesh, sec=6
        )
        # sau calib, reset lại capture vị trí khung hình
        cap.release()
        cap = cv2.VideoCapture(args.cam)

    # ==== Tham số smoothing / logic ====
    PROB_WIN = 15               # số frame để lấy trung bình prob
    prob_window = deque(maxlen=PROB_WIN)

    CLOSED_STRONG_FRAMES = 15   # số frame liên tiếp để báo
    drowsy_counter = 0

    LOST_THR = 20
    lost_cnt = 0

    print("=== START MONITORING (ESC để thoát) ===")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = face_mesh.process(rgb)

        if not res.multi_face_landmarks:
            lost_cnt += 1
            if lost_cnt > LOST_THR:
                cv2.putText(frame, "FACE LOST!", (20, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
                beep(900, 300)
            cv2.imshow("DMS", frame)
            if cv2.waitKey(1) & 0xFF == 27:
                break
            continue

        lost_cnt = 0
        lm = res.multi_face_landmarks[0].landmark
        pts = np.array([[p.x * w, p.y * h] for p in lm])

        left  = pts[LEFT_EYE]
        right = pts[RIGHT_EYE]
        mouth = pts[MOUTH]

        EAR = (calc_EAR(left) + calc_EAR(right)) / 2.0
        MAR = calc_MAR(mouth)

        # Model prob drowsy
        face_tensor = preprocess_face(frame).to(device)
        with torch.no_grad():
            out = model(face_tensor)
            prob_drowsy = F.softmax(out, dim=1)[0, 0].item()

        prob_window.append(prob_drowsy)
        prob_smooth = float(np.mean(prob_window))

        # ===== Logic kết hợp =====
        cond_cnn   = prob_smooth > PROB_THR
        cond_eyes  = EAR < EAR_THR
        cond_mouth = MAR > MAR_THR

        score = int(cond_cnn) + int(cond_eyes) + int(cond_mouth)

        if score >= 2:     # ít nhất 2 dấu hiệu xấu cùng lúc
            drowsy_counter += 1
        else:
            drowsy_counter = max(0, drowsy_counter - 1)

        # Vẽ thông tin
        cv2.putText(frame, f"EAR:{EAR:.3f}", (10, h-70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        cv2.putText(frame, f"MAR:{MAR:.3f}", (10, h-45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        cv2.putText(frame, f"p_d:{prob_smooth:.2f}", (10, h-20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

        # Cảnh báo
        if drowsy_counter >= CLOSED_STRONG_FRAMES:
            cv2.putText(frame, "DROWSY!!!", (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
            beep()
        else:
            cv2.putText(frame, "OK", (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)

        cv2.imshow("DMS", frame)
        if cv2.waitKey(1) & 0xFF == 27:  # ESC
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
