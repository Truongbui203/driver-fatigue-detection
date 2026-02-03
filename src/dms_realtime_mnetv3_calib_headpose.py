# dms_realtime_mnetv3_calib_headpose.py
# Realtime Driver Drowsiness Detection (Phiên bản PRO)
#  - MobileNetV3 (mnetv3_images_best.pth) phân loại Drowsy / Non Drowsy
#  - Calibration cá nhân (EAR, MAR, tilt, p_drowsy) 5–7 giây đầu
#  - Head pose: phát hiện cúi gục đầu dựa trên tilt_ratio
#  - EAR + MAR + head_down + model + smoothing

import cv2
import time
import argparse
from collections import deque
import numpy as np
import torch
import torch.nn.functional as F
import mediapipe as mp

from model_mobilenetv3 import create_mobilenet_v3


# ===== ĐƯỜNG DẪN MODEL =====
DEFAULT_MODEL_PATH = r"D:\BCTN\DMS_DriverFatigue\models\mnetv3_images_best.pth"

# FaceMesh landmarks
LEFT_EYE  = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]
MOUTH     = [13, 14, 78, 308]
NOSE_TIP  = 1
CHIN      = 152
EYES_ALL  = LEFT_EYE + RIGHT_EYE

# Calibration
CALIB_DURATION_SEC = 7.0
CALIB_MIN_SAMPLES  = 80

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


# ===== EAR / MAR =====
def dist(a, b):
    return np.linalg.norm(a - b)


def calc_EAR(pts):
    A = dist(pts[1], pts[5])
    B = dist(pts[2], pts[4])
    C = dist(pts[0], pts[3]) + 1e-6
    return (A + B) / (2.0 * C)


def calc_MAR(pts):
    return dist(pts[0], pts[1]) / (dist(pts[2], pts[3]) + 1e-6)


# ===== Tiền xử lý cho MobileNetV3 =====
def preprocess_face(face_img, img_size=128, device="cpu"):
    face_img = cv2.resize(face_img, (img_size, img_size))
    face_img = cv2.GaussianBlur(face_img, (3, 3), 0)
    face_img = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
    face_img = face_img.astype(np.float32) / 255.0
    face_img = np.transpose(face_img, (2, 0, 1))
    tensor = torch.from_numpy(face_img).unsqueeze(0).to(device)
    return tensor


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cam", type=int, default=0)
    parser.add_argument("--model_path", type=str, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--win_size", type=int, default=30,
                        help="cửa sổ smoothing cho p_drowsy")
    parser.add_argument("--thr_prob", type=float, default=0.75,
                        help="ngưỡng mặc định cho p_drowsy (sẽ được calib lại nếu bật calib)")
    parser.add_argument("--ear_thr", type=float, default=0.19,
                        help="ngưỡng mặc định EAR (sẽ được calib lại nếu bật calib)")
    parser.add_argument("--mar_thr", type=float, default=0.6,
                        help="ngưỡng mặc định MAR (sẽ được calib lại nếu bật calib)")
    parser.add_argument("--closed_frames_thr", type=int, default=18)
    parser.add_argument("--lost_thr", type=int, default=20)
    parser.add_argument("--head_frames_thr", type=int, default=15,
                        help="số frame head_down liên tục để cảnh báo")
    parser.add_argument("--no_calib", action="store_true",
                        help="tắt calibration (dùng ngưỡng cố định)")
    parser.add_argument("--show_ear", action="store_true")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Using device: {device}")

    # ===== Load model =====
    model = create_mobilenet_v3(num_classes=2)
    ckpt = torch.load(args.model_path, map_location=device)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        model.load_state_dict(ckpt["model_state_dict"])
    else:
        model.load_state_dict(ckpt)
    model.to(device)
    model.eval()
    print("[INFO] Model loaded!")

    # ===== MediaPipe FaceMesh =====
    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    cap = cv2.VideoCapture(args.cam)
    if not cap.isOpened():
        print("[ERROR] Không mở được camera")
        return

    # Histories
    prob_hist = deque(maxlen=args.win_size)
    ear_hist = deque(maxlen=15)
    mar_hist = deque(maxlen=15)
    tilt_hist = deque(maxlen=15)
    bbox_hist = deque(maxlen=5)

    closed_frames = 0
    head_down_frames = 0
    lost_frames = 0

    last_beep_time = 0.0
    BEEP_COOLDOWN = 2.0

    # ===== Calibration data =====
    do_calib = not args.no_calib
    calib_started = False
    calib_done = False
    calib_t0 = 0.0
    calib_ears = []
    calib_mars = []
    calib_pd = []
    calib_tilts = []

    ear_thr = args.ear_thr
    mar_thr = args.mar_thr
    thr_prob = args.thr_prob
    tilt_down_thr = 0.25  # sẽ chỉnh lại sau calib

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[INFO] Không đọc được frame, thoát...")
            break

        h, w = frame.shape[:2]
        frame_blur = cv2.GaussianBlur(frame, (5, 5), 0)
        rgb = cv2.cvtColor(frame_blur, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb)

        status_text = "NO FACE"
        color = (0, 255, 255)
        p_drowsy_smooth = 0.0
        ear_val = 0.0
        mar_val = 0.0
        tilt_val = 0.0

        now = time.time()

        if results.multi_face_landmarks:
            lost_frames = 0
            face_landmarks = results.multi_face_landmarks[0].landmark
            pts = np.array([[lm.x * w, lm.y * h] for lm in face_landmarks])

            # ===== EAR / MAR =====
            left_pts = pts[LEFT_EYE]
            right_pts = pts[RIGHT_EYE]
            mouth_pts = pts[MOUTH]

            ear_left = calc_EAR(left_pts)
            ear_right = calc_EAR(right_pts)
            ear_raw = (ear_left + ear_right) / 2.0
            ear_hist.append(ear_raw)
            ear_val = float(np.mean(ear_hist))

            mar_raw = calc_MAR(mouth_pts)
            mar_hist.append(mar_raw)
            mar_val = float(np.mean(mar_hist))

            # ===== Head tilt (pitch ~ cúi đầu) =====
            eyes_y = np.mean(pts[EYES_ALL, 1])
            nose_y = pts[NOSE_TIP, 1]
            chin_y = pts[CHIN, 1]
            face_h = max(chin_y - eyes_y, 1e-6)
            tilt_ratio_raw = (nose_y - eyes_y) / face_h
            tilt_hist.append(tilt_ratio_raw)
            tilt_val = float(np.mean(tilt_hist))

            # ===== BBox mặt (smooth) =====
            x_min = int(np.min(pts[:, 0]))
            x_max = int(np.max(pts[:, 0]))
            y_min = int(np.min(pts[:, 1]))
            y_max = int(np.max(pts[:, 1]))

            dx = (x_max - x_min) // 8
            dy = (y_max - y_min) // 8
            x_min = max(0, x_min - dx)
            x_max = min(w - 1, x_max + dx)
            y_min = max(0, y_min - dy)
            y_max = min(h - 1, y_max + dy)

            bbox_hist.append([x_min, y_min, x_max, y_max])
            bb = np.mean(bbox_hist, axis=0).astype(int)
            x_min, y_min, x_max, y_max = bb

            face_crop = frame[y_min:y_max, x_min:x_max]
            if face_crop.size == 0:
                face_crop = frame

            # ===== Model predict =====
            inp = preprocess_face(face_crop, img_size=128, device=device)
            with torch.no_grad():
                logits = model(inp)
                probs = F.softmax(logits, dim=1)[0].cpu().numpy()
                p_drowsy = float(probs[1])  # lớp 1 = Drowsy

            prob_hist.append(p_drowsy)
            p_drowsy_smooth = float(np.mean(prob_hist))

            # ===== CALIBRATION PHASE =====
            if do_calib and not calib_done:
                if not calib_started:
                    calib_started = True
                    calib_t0 = now
                    print("[CALIB] Bắt đầu calibration: vui lòng nhìn thẳng, mở mắt bình thường trong ~7 giây...")
                # chỉ lưu nếu còn trong thời gian calib
                if now - calib_t0 <= CALIB_DURATION_SEC:
                    calib_ears.append(ear_val)
                    calib_mars.append(mar_val)
                    calib_pd.append(p_drowsy_smooth)
                    calib_tilts.append(tilt_val)
                    status_text = "CALIBRATING... (nhin thang, mo mat)"
                    color = (255, 255, 0)
                else:
                    if len(calib_ears) >= CALIB_MIN_SAMPLES:
                        ear_mean = float(np.mean(calib_ears))
                        mar_mean = float(np.mean(calib_mars))
                        pd_mean  = float(np.mean(calib_pd))
                        tilt_mean = float(np.mean(calib_tilts))

                        ear_thr = max(0.15, min(ear_mean * 0.75, 0.28))
                        mar_thr = mar_mean * 1.7
                        thr_prob = max(pd_mean + 0.2, 0.6)
                        thr_prob = min(thr_prob, 0.9)
                        tilt_down_thr = tilt_mean + 0.06

                        calib_done = True
                        print("[CALIB] Done.")
                        print(f"       EAR_mean={ear_mean:.3f} -> ear_thr={ear_thr:.3f}")
                        print(f"       MAR_mean={mar_mean:.3f} -> mar_thr={mar_thr:.3f}")
                        print(f"       p_drowsy_mean={pd_mean:.3f} -> thr_prob={thr_prob:.3f}")
                        print(f"       tilt_mean={tilt_mean:.3f} -> tilt_down_thr={tilt_down_thr:.3f}")
                    else:
                        # không đủ mẫu -> dùng ngưỡng mặc định
                        calib_done = True
                        print("[CALIB] Không đủ mẫu, dùng ngưỡng mặc định.")
            else:
                # ===== HẬU CALIB: DROWSY LOGIC =====
                # EAR: đếm số frame mắt nhắm
                if ear_val < ear_thr:
                    closed_frames += 1
                else:
                    closed_frames = max(0, closed_frames - 1)

                # Head down: tilt > tilt_down_thr
                if tilt_val > tilt_down_thr:
                    head_down_frames += 1
                else:
                    head_down_frames = max(0, head_down_frames - 1)

                cond_model = p_drowsy_smooth > thr_prob
                cond_eyes = closed_frames >= args.closed_frames_thr
                cond_yawn = mar_val > mar_thr and closed_frames > 5
                cond_head = head_down_frames >= args.head_frames_thr

                drowsy = False
                reason = ""

                if cond_model:
                    drowsy = True
                    reason = "MODEL"
                elif cond_eyes:
                    drowsy = True
                    reason = "EYES"
                elif cond_head:
                    drowsy = True
                    reason = "HEAD"
                elif cond_yawn:
                    drowsy = True
                    reason = "YAWN"

                if drowsy:
                    status_text = f"DROWSY ({reason})"
                    color = (0, 0, 255)
                    if now - last_beep_time > BEEP_COOLDOWN:
                        beep()
                        last_beep_time = now
                else:
                    status_text = "AWAKE"
                    color = (0, 255, 0)

                cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), color, 2)

        else:
            # Không thấy mặt
            lost_frames += 1
            if lost_frames > args.lost_thr:
                status_text = "NO FACE / HEAD DOWN?"
                color = (0, 165, 255)
                if now - last_beep_time > BEEP_COOLDOWN:
                    beep()
                    last_beep_time = now
            else:
                status_text = "SEARCHING FACE..."
                color = (255, 255, 0)

        # ===== Overlay thông tin =====
        cv2.putText(frame, f"Status: {status_text}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        cv2.putText(frame, f"p_drowsy(sm): {p_drowsy_smooth:.2f}",
                    (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 2)

        if args.show_ear:
            cv2.putText(frame, f"EAR: {ear_val:.3f}", (10, 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (255, 255, 255), 2)
            cv2.putText(frame, f"MAR: {mar_val:.3f}", (10, 120),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (255, 255, 255), 2)
            cv2.putText(frame, f"tilt: {tilt_val:.3f}", (10, 150),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (255, 255, 255), 2)

        cv2.imshow("DMS Realtime - MobileNetV3 (Calib + HeadPose)", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
