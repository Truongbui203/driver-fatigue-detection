# dms_realtime_mnetv3.py
# Realtime Driver Drowsiness Detection using:
#   - MediaPipe FaceMesh để tìm mặt
#   - MobileNetV3 (model bạn vừa train) để phân loại Drowsy / Non-drowsy
#   - Smoothing theo thời gian để giảm báo sai
#
# Chạy:
#   (dms_mnet) python dms_realtime_mnetv3.py --cam 0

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


# ===== ImageNet mean/std (giống lúc train) =====
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

IMG_SIZE = 160
NUM_CLASSES = 2  # 0: non-drowsy, 1: drowsy


# =========================
# Tiện ích: tiền xử lý ảnh
# =========================
def preprocess_face(face_bgr, device):
    """
    face_bgr: ảnh BGR crop từ frame (numpy H,W,3)
    return: tensor [1,3,160,160] đã normalize, to(device)
    """
    # BGR -> RGB
    face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)

    # Resize
    face_rgb = cv2.resize(face_rgb, (IMG_SIZE, IMG_SIZE))

    # [H,W,3] -> [3,H,W], [0,1]
    face_tensor = torch.from_numpy(face_rgb).permute(2, 0, 1).float() / 255.0

    # Normalize
    face_tensor = (face_tensor - IMAGENET_MEAN) / IMAGENET_STD

    # Add batch dimension
    face_tensor = face_tensor.unsqueeze(0).to(device)

    return face_tensor


# =========================
# Tính EAR/MAR (optional)
# =========================
def euclidean_dist(a, b):
    return math.dist(a, b)


def compute_ear(landmarks, idxs):
    """
    EAR tính trên 6 điểm quanh 1 mắt
    landmarks: list[(x,y)] đã scale về pixel
    idxs: tuple/list 6 index tương ứng
    """
    try:
        p = [landmarks[i] for i in idxs]
        # công thức EAR cổ điển: (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||)
        dist1 = euclidean_dist(p[1], p[5])
        dist2 = euclidean_dist(p[2], p[4])
        dist3 = euclidean_dist(p[0], p[3])
        ear = (dist1 + dist2) / (2.0 * dist3 + 1e-6)
        return ear
    except Exception:
        return None


def compute_mar(landmarks, idxs):
    """
    MAR (mouth aspect ratio) trên vài điểm quanh miệng
    """
    try:
        p = [landmarks[i] for i in idxs]
        # công thức tương tự: (||p2-p8|| + ||p3-p7|| + ||p4-p6||) / (3 * ||p1-p5||)
        dist1 = euclidean_dist(p[1], p[7])
        dist2 = euclidean_dist(p[2], p[6])
        dist3 = euclidean_dist(p[3], p[5])
        dist4 = euclidean_dist(p[0], p[4])
        mar = (dist1 + dist2 + dist3) / (3.0 * dist4 + 1e-6)
        return mar
    except Exception:
        return None


# =========================
# Main realtime
# =========================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cam", type=int, default=0, help="camera index")
    ap.add_argument("--win_size", type=int, default=30,
                    help="số frame dùng để làm mượt (PERCLOS trên p_drowsy)")
    ap.add_argument("--thr_prob", type=float, default=0.7,
                    help="ngưỡng trung bình p_drowsy để coi là buồn ngủ")
    ap.add_argument("--show_ear", action="store_true",
                    help="hiện thêm EAR/MAR (optional)")
    args = ap.parse_args()

    # Thiết bị
    if torch.cuda.is_available():
        device = torch.device("cuda:0")
        print("🚀 Using GPU:", torch.cuda.get_device_name(0))
    else:
        device = torch.device("cpu")
        print("⚠ CUDA not available, dùng CPU")

    # Load model
    model = create_mobilenet_v3(num_classes=NUM_CLASSES, pretrained=False)
    model_path = "../models/mnetv3_best.pth"
    print("🔁 Đang load model từ:", model_path)
    state = torch.load(model_path, map_location=device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    print("✅ Model loaded.")

    # MediaPipe FaceMesh
    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

    # Camera
    cap = cv2.VideoCapture(args.cam)
    if not cap.isOpened():
        print("❌ Không mở được camera", args.cam)
        return

    # Queue để làm mượt p_drowsy
    prob_queue = deque(maxlen=args.win_size)

    # Các index EAR/MAR cho Mediapipe (tương đối, có thể chỉnh thêm)
    # Đây là các index tham khảo; nếu bạn có file cũ EAR chuẩn thì thay bằng index ở đó.
    LEFT_EYE_IDXS = (33, 160, 158, 133, 153, 144)   # [p1,p2,p3,p4,p5,p6]
    RIGHT_EYE_IDXS = (362, 385, 387, 263, 373, 380)
    MOUTH_IDXS = (78, 81, 13, 311, 308, 402, 14, 178)  # [p1..p8] cho MAR

    last_state = "AWAKE"
    last_beep_time = 0.0
    BEEP_COOLDOWN = 3.0  # giây

    fps_time = time.time()
    frame_count = 0

    print("▶ Bắt đầu realtime. Nhấn ESC để thoát.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("❌ Không đọc được frame từ camera.")
            break

        frame_count += 1
        h, w, _ = frame.shape

        # BGR -> RGB cho mediapipe
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = face_mesh.process(rgb)
        rgb.flags.writeable = True

        face_box = None
        face_crop = None
        landmarks_px = None

        if results.multi_face_landmarks:
            face_landmarks = results.multi_face_landmarks[0]

            xs = []
            ys = []
            landmarks_px = []
            for lm in face_landmarks.landmark:
                px = int(lm.x * w)
                py = int(lm.y * h)
                xs.append(px)
                ys.append(py)
                landmarks_px.append((px, py))

            x_min, x_max = max(min(xs), 0), min(max(xs), w - 1)
            y_min, y_max = max(min(ys), 0), min(max(ys), h - 1)

            # mở rộng box chút cho chắc
            dx = int((x_max - x_min) * 0.1)
            dy = int((y_max - y_min) * 0.1)
            x_min = max(x_min - dx, 0)
            x_max = min(x_max + dx, w - 1)
            y_min = max(y_min - dy, 0)
            y_max = min(y_max + dy, h - 1)

            face_box = (x_min, y_min, x_max, y_max)
            face_crop = frame[y_min:y_max, x_min:x_max]

        # Nếu có mặt, mới gọi model
        p_drowsy = 0.0
        ear_avg = None
        mar = None

        if face_crop is not None and face_crop.size > 0:
            # ----- CNN predict -----
            with torch.no_grad():
                face_tensor = preprocess_face(face_crop, device)
                logits = model(face_tensor)
                probs = F.softmax(logits, dim=1)
                p_drowsy = probs[0, 1].item()

            # ----- EAR/MAR (optional) -----
            if args.show_ear and landmarks_px is not None:
                ear_left = compute_ear(landmarks_px, LEFT_EYE_IDXS)
                ear_right = compute_ear(landmarks_px, RIGHT_EYE_IDXS)
                if ear_left is not None and ear_right is not None:
                    ear_avg = (ear_left + ear_right) / 2.0

                mar = compute_mar(landmarks_px, MOUTH_IDXS)

                # Có thể tinh chỉnh p_drowsy theo EAR/MAR nếu muốn:
                # if ear_avg is not None:
                #     if ear_avg > 0.28 and mar is not None and mar < 0.5:
                #         # mắt mở khá to + không ngáp -> giảm nghi ngờ buồn ngủ
                #         p_drowsy *= 0.7
                #     elif ear_avg < 0.20 or (mar is not None and mar > 0.8):
                #         # mắt díp hoặc ngáp to -> tăng xác suất buồn ngủ
                #         p_drowsy = min(1.0, p_drowsy + 0.15)

        # Cập nhật queue smoothing
        prob_queue.append(p_drowsy)
        avg_p = sum(prob_queue) / len(prob_queue) if len(prob_queue) > 0 else 0.0

        # Quyết định trạng thái
        if avg_p > args.thr_prob:
            state = "DROWSY"
        else:
            state = "AWAKE"

        # Beep nếu chuyển sang DROWSY
        now = time.time()
        if state == "DROWSY" and (last_state != "DROWSY") and (now - last_beep_time > BEEP_COOLDOWN):
            beep()
            last_beep_time = now
        last_state = state

        # Vẽ UI
        # Bounding box
        if face_box is not None:
            (x1, y1, x2, y2) = face_box
            color_box = (0, 0, 255) if state == "DROWSY" else (0, 255, 0)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color_box, 2)

        # Nền status
        status_text = f"{state}"
        prob_text = f"p_drowsy: {p_drowsy:.2f} | avg: {avg_p:.2f}"
        if args.show_ear:
            ear_text = f"EAR: {ear_avg:.3f}" if ear_avg is not None else "EAR: --"
            mar_text = f"MAR: {mar:.3f}" if mar is not None else "MAR: --"
        else:
            ear_text = mar_text = ""

        # Vẽ thanh nền phía trên
        bar_h = 80 if args.show_ear else 60
        bar_color = (0, 0, 255) if state == "DROWSY" else (0, 128, 0)
        cv2.rectangle(frame, (0, 0), (w, bar_h), bar_color, -1)

        # Text
        cv2.putText(frame, status_text, (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(frame, prob_text, (10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        if args.show_ear:
            cv2.putText(frame, ear_text, (10, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            cv2.putText(frame, mar_text, (200, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        # FPS
        if frame_count % 10 == 0:
            now = time.time()
            fps = 10.0 / (now - fps_time)
            fps_time = now
        else:
            fps = None
        if fps is not None:
            cv2.putText(frame, f"FPS: {fps:.1f}", (w - 120, bar_h - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        cv2.imshow("DMS – MobileNetV3 + FaceMesh", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # ESC
            break

    cap.release()
    cv2.destroyAllWindows()
    face_mesh.close()
    print("⏹ Kết thúc.")


if __name__ == "__main__":
    main()
