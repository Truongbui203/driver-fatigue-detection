# dms_realtime_mnetv3_fixed.py
# Realtime Driver Drowsiness Detection using:
#   - MediaPipe FaceMesh để tìm mặt
#   - MobileNetV3 (model bạn train) để phân loại Drowsy / Non-drowsy
#   - EAR/MAR + head down + smoothing theo thời gian
#
# Chạy ví dụ:
#   (dms_mnet) python dms_realtime_mnetv3_fixed.py --cam 0 --show_ear
#
# Lưu ý:
#   - Nhớ sửa MODEL_PATH đúng file .pth của bạn.
#   - Nếu muốn chỉnh ngưỡng: dùng các tham số CLI bên dưới.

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


# ========== CẤU HÌNH ==========

MODEL_PATH = "best_mnetv3.pth"   # <-- SỬA LẠI CHO ĐÚNG FILE .pth CỦA BẠN

# Landmarks quanh mắt / miệng
LEFT_EYE  = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]
MOUTH     = [13, 14, 78, 308]

# ===== Beep (Windows) =====
try:
    import winsound
    HAVE_WINSOUND = True
except ImportError:
    HAVE_WINSOUND = False


def beep(freq=1200, dur_ms=400):
    if HAVE_WINSOUND:
        try:
            winsound.Beep(int(freq), int(dur_ms))
        except Exception:
            pass


# ========== HÀM TÍNH EAR / MAR ==========

def dist(a, b):
    return np.linalg.norm(a - b)


def calc_EAR(pts):
    """
    pts: np.array shape (6,2): [p0..p5]
    """
    A = dist(pts[1], pts[5])
    B = dist(pts[2], pts[4])
    C = dist(pts[0], pts[3]) + 1e-6
    return (A + B) / (2.0 * C)


def calc_MAR(pts):
    """
    pts: np.array shape (4,2): [top, bottom, left, right]
    """
    return dist(pts[0], pts[1]) / (dist(pts[2], pts[3]) + 1e-6)


# ========== HEAD POSE (ĐƠN GIẢN: DÙNG YAW/PITCH TƯƠNG ĐỐI) ==========

def calc_head_tilt_y(face_landmarks, w, h):
    """
    Dùng một cách đơn giản: lấy mắt trái/phải + mũi để xấp xỉ độ nghiêng.
    Trả về giá trị ~ 'mặt cúi xuống' dựa trên toạ độ y tương đối.
    """
    # vài điểm tham khảo
    idx_nose = 1         # gần mũi
    idx_forehead = 10    # gần trán

    nose = face_landmarks[idx_nose]
    forehead = face_landmarks[idx_forehead]

    nose_y = nose.y * h
    fh_y   = forehead.y * h

    # mặt cúi xuống -> mũi gần đỉnh frame (nose_y nhỏ hơn)
    tilt_y = (fh_y - nose_y) / (h + 1e-6)
    return tilt_y


# ========== TIỀN XỬ LÝ ẢNH CHO MODEL ==========

def preprocess_face(face_img, img_size=128, device="cpu"):
    """
    face_img: BGR, np.uint8
    Trả về tensor [1,3,H,W] float32
    """
    face_img = cv2.resize(face_img, (img_size, img_size))
    # giảm nhiễu nhẹ
    face_img = cv2.GaussianBlur(face_img, (3, 3), 0)
    # BGR -> RGB
    face_img = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
    face_img = face_img.astype(np.float32) / 255.0
    # HWC -> CHW
    face_img = np.transpose(face_img, (2, 0, 1))
    tensor = torch.from_numpy(face_img).unsqueeze(0).to(device)
    return tensor


# ========== MAIN ==========

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cam", type=int, default=0, help="Chọn camera index")
    parser.add_argument("--model_path", type=str, default=MODEL_PATH,
                        help="Đường dẫn model MobileNetV3 .pth")
    parser.add_argument("--win_size", type=int, default=30,
                        help="Số frame dùng để smoothing model prob")
    parser.add_argument("--thr_prob", type=float, default=0.7,
                        help="Ngưỡng xác suất model (p_drowsy)")
    parser.add_argument("--show_ear", action="store_true",
                        help="Hiển thị EAR/MAR lên khung hình")
    parser.add_argument("--ear_thr", type=float, default=0.22,
                        help="Ngưỡng EAR mắt nhắm")
    parser.add_argument("--mar_thr", type=float, default=0.6,
                        help="Ngưỡng MAR ngáp")
    parser.add_argument("--closed_frames_thr", type=int, default=15,
                        help="Số frame mắt nhắm liên tục => cảnh báo")
    parser.add_argument("--lost_thr", type=int, default=15,
                        help="Số frame mất mặt liên tục => coi như cúi đầu/drowsy")

    args = parser.parse_args()

    # ---- Thiết bị ----
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Using device: {device}")

    # ---- Load model ----
    model = create_mobilenet_v3(num_classes=2)
    ckpt = torch.load(args.model_path, map_location=device)

    # tuỳ cách bạn save, có thể là:
    #   torch.save(model.state_dict(), path)
    # hoặc: torch.save({"model_state_dict": model.state_dict(), ...}, path)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        model.load_state_dict(ckpt["model_state_dict"])
    else:
        model.load_state_dict(ckpt)

    model.to(device)
    model.eval()
    print("[INFO] Model loaded!")

    # ---- MediaPipe FaceMesh ----
    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
        refine_landmarks=True,      # cho mắt/môi chính xác hơn
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    # ---- Video capture ----
    cap = cv2.VideoCapture(args.cam)
    if not cap.isOpened():
        print("[ERROR] Không mở được camera")
        return

    # ---- Các biến smoothing ----
    prob_hist = deque(maxlen=args.win_size)
    ear_hist  = deque(maxlen=10)
    mar_hist  = deque(maxlen=10)

    closed_frames = 0
    lost_frames   = 0

    last_beep_time = 0
    BEEP_COOLDOWN = 2.0   # 2 giây mới cho beep 1 lần

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[INFO] Không đọc được frame, thoát...")
            break

        # BUG cũ: dùng frame.shape() -> TypeError
        # ĐÚNG: frame.shape[:2]
        h, w = frame.shape[:2]

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb)

        status_text = "AWAKE"
        color = (0, 255, 0)
        p_drowsy_smoothed = 0.0
        ear_val = 0.0
        mar_val = 0.0

        if results.multi_face_landmarks:
            lost_frames = 0

            face_landmarks = results.multi_face_landmarks[0].landmark
            pts = np.array([[lm.x * w, lm.y * h] for lm in face_landmarks])

            # ----- EAR -----
            left = pts[LEFT_EYE]
            right = pts[RIGHT_EYE]
            ear_left  = calc_EAR(left)
            ear_right = calc_EAR(right)
            ear_val   = (ear_left + ear_right) / 2.0
            ear_hist.append(ear_val)

            # ----- MAR -----
            mouth_pts = pts[MOUTH]
            mar_val = calc_MAR(mouth_pts)
            mar_hist.append(mar_val)

            # ----- HEAD (đơn giản) -----
            tilt_y = calc_head_tilt_y(face_landmarks, w, h)
            head_down = tilt_y < -0.05  # tuỳ chỉnh, < 0 nghĩa mũi cao hơn trán

            # ----- Crop face cho model -----
            x_min = int(np.min(pts[:, 0]))
            x_max = int(np.max(pts[:, 0]))
            y_min = int(np.min(pts[:, 1]))
            y_max = int(np.max(pts[:, 1]))

            # thêm margin
            dx = (x_max - x_min) // 8
            dy = (y_max - y_min) // 8
            x_min = max(0, x_min - dx)
            x_max = min(w, x_max + dx)
            y_min = max(0, y_min - dy)
            y_max = min(h, y_max + dy)

            face_crop = frame[y_min:y_max, x_min:x_max]
            if face_crop.size == 0:
                # fallback: dùng cả frame
                face_crop = frame

            inp = preprocess_face(face_crop, img_size=128, device=device)

            with torch.no_grad():
                logits = model(inp)
                probs = F.softmax(logits, dim=1)[0].cpu().numpy()
                p_drowsy = float(probs[1])  # giả sử lớp 1 = Drowsy

            prob_hist.append(p_drowsy)
            p_drowsy_smoothed = float(np.mean(prob_hist))

            # ----- LOGIC CẢNH BÁO (kết hợp model + EAR + MAR + head_down) -----
            # mắt nhắm?
            if ear_val < args.ear_thr:
                closed_frames += 1
            else:
                closed_frames = max(0, closed_frames - 1)

            # điều kiện drowsy:
            cond_model  = p_drowsy_smoothed > args.thr_prob
            cond_eyes   = closed_frames > args.closed_frames_thr
            cond_yawn   = mar_val > args.mar_thr
            cond_head   = head_down

            if cond_model or (cond_eyes and cond_yawn) or (cond_head and cond_model):
                status_text = "DROWSY"
                color = (0, 0, 255)
                now = time.time()
                if now - last_beep_time > BEEP_COOLDOWN:
                    beep()
                    last_beep_time = now
            else:
                status_text = "AWAKE"
                color = (0, 255, 0)

            # Vẽ khung quanh mặt
            cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), color, 2)

        else:
            # không thấy mặt
            lost_frames += 1
            if lost_frames > args.lost_thr:
                status_text = "NO FACE / HEAD DOWN?"
                color = (0, 165, 255)  # cam
                now = time.time()
                if now - last_beep_time > BEEP_COOLDOWN:
                    beep()
                    last_beep_time = now
            else:
                status_text = "SEARCHING FACE..."
                color = (255, 255, 0)

        # ----- Overlay thông tin -----
        cv2.putText(frame, f"Status: {status_text}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        if prob_hist:
            cv2.putText(frame, f"p_drowsy (smooth): {p_drowsy_smoothed:.2f}",
                        (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        if args.show_ear:
            cv2.putText(frame, f"EAR: {ear_val:.3f}", (10, 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(frame, f"MAR: {mar_val:.3f}", (10, 120),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        cv2.imshow("DMS Realtime - MobileNetV3 + MediaPipe", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # ESC
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
