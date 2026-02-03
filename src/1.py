# dms_realtime_mnetv3_final.py
# Realtime Driver Drowsiness & Distraction Detection
#  - MediaPipe FaceMesh để tìm mặt
#  - MobileNetV3 (mnetv3_images_best.pth) để phân loại Drowsy / Non Drowsy
#  - EAR + đếm số frame mắt nhắm để hỗ trợ
#  - PERCLOS dựa trên EAR
#  - Head Pose (Pitch, Yaw, Roll) để phát hiện quay đầu / cúi đầu lâu (KHÔNG cộng vào fatigue_score)
#  - Khung sườn detect dùng điện thoại (phone near face)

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


# ===== CONFIG =====
DEFAULT_MODEL_PATH = r"D:\BCTN\DMS_DriverFatigue\models\mnetv3_images_best.pth"

# MediaPipe landmarks (FaceMesh)
LEFT_EYE  = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]
MOUTH     = [13, 14, 78, 308]

HEAD_POSE_LANDMARKS = {
    "nose_tip": 1,
    "left_eye_outer": 33,
    "right_eye_outer": 263,
    "mouth_left": 61,
    "mouth_right": 291,
    "chin": 199,
}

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


def majority_state(states):
    """
    Lấy trạng thái xuất hiện nhiều nhất trong deque state_history
    để tránh đổi trạng thái liên tục.
    """
    if not states:
        return "AWAKE"
    counts = {}
    for s in states:
        counts[s] = counts.get(s, 0) + 1
    return max(counts, key=counts.get)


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


# ===== Head Pose Estimation (Pitch, Yaw, Roll) =====
def estimate_head_pose(pts, frame_w, frame_h):
    try:
        nose_tip_idx = HEAD_POSE_LANDMARKS["nose_tip"]
        left_eye_idx = HEAD_POSE_LANDMARKS["left_eye_outer"]
        right_eye_idx = HEAD_POSE_LANDMARKS["right_eye_outer"]
        mouth_l_idx = HEAD_POSE_LANDMARKS["mouth_left"]
        mouth_r_idx = HEAD_POSE_LANDMARKS["mouth_right"]
        chin_idx = HEAD_POSE_LANDMARKS["chin"]

        image_points = np.array([
            pts[nose_tip_idx],
            pts[left_eye_idx],
            pts[right_eye_idx],
            pts[mouth_l_idx],
            pts[mouth_r_idx],
            pts[chin_idx],
        ], dtype="double")

        model_points = np.array([
            [0.0,   0.0,   0.0],
            [-30.0, -30.0, -30.0],
            [30.0,  -30.0, -30.0],
            [-25.0,  30.0, -30.0],
            [25.0,   30.0, -30.0],
            [0.0,    60.0, -30.0],
        ], dtype="double")

        focal_length = frame_w
        center = (frame_w / 2, frame_h / 2)
        camera_matrix = np.array([
            [focal_length, 0, center[0]],
            [0, focal_length, center[1]],
            [0, 0, 1],
        ], dtype="double")

        dist_coeffs = np.zeros((4, 1))

        success, rvec, tvec = cv2.solvePnP(
            model_points, image_points, camera_matrix, dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE
        )
        if not success:
            return 0.0, 0.0, 0.0

        R, _ = cv2.Rodrigues(rvec)

        sy = math.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)
        singular = sy < 1e-6

        if not singular:
            pitch = math.degrees(math.atan2(R[2, 1], R[2, 2]))
            yaw = math.degrees(math.atan2(-R[2, 0], sy))
            roll = math.degrees(math.atan2(R[1, 0], R[0, 0]))
        else:
            pitch = math.degrees(math.atan2(-R[1, 2], R[1, 1]))
            yaw = math.degrees(math.atan2(-R[2, 0], sy))
            roll = 0.0

        return pitch, yaw, roll
    except Exception:
        return 0.0, 0.0, 0.0


# ===== Detect dùng điện thoại (khung sườn) =====
def detect_phone_near_face(frame, bbox):
    # TODO: model detect điện thoại
    return 0.0


# ===== Tiền xử lý ảnh cho MobileNetV3 =====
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
    parser.add_argument("--win_size", type=int, default=30)
    parser.add_argument("--thr_prob", type=float, default=0.75)
    parser.add_argument("--show_ear", action="store_true")
    parser.add_argument("--ear_thr", type=float, default=0.19)
    parser.add_argument("--mar_thr", type=float, default=0.6)
    parser.add_argument("--closed_frames_thr", type=int, default=18)
    parser.add_argument("--lost_thr", type=int, default=20)

    # PERCLOS
    parser.add_argument("--perclos_win", type=int, default=300)
    parser.add_argument("--perclos_thr", type=float, default=0.5)

    # Head pose
    parser.add_argument("--show_pose", action="store_true")
    parser.add_argument("--yaw_thr", type=float, default=35.0)         # nới lỏng
    parser.add_argument("--pitch_down_thr", type=float, default=-25.0) # nới lỏng
    parser.add_argument("--headpose_frames_thr", type=int, default=20)

    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Using device: {device}")

    model = create_mobilenet_v3(num_classes=2)
    ckpt = torch.load(args.model_path, map_location=device)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        model.load_state_dict(ckpt["model_state_dict"])
    else:
        model.load_state_dict(ckpt)
    model.to(device)
    model.eval()
    print("[INFO] Drowsiness model loaded!")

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

    prob_hist = deque(maxlen=args.win_size)
    ear_hist = deque(maxlen=15)
    mar_hist = deque(maxlen=15)
    bbox_hist = deque(maxlen=5)
    perclos_flags = deque(maxlen=args.perclos_win)

    closed_frames = 0
    lost_frames = 0
    head_side_frames = 0
    head_down_frames = 0
    phone_frames = 0

    last_beep_time = 0.0
    BEEP_COOLDOWN = 2.0

    fatigue_score = 0.0
    state_history = deque(maxlen=30)

    prev_cond_model = False
    prev_cond_eyes = False
    prev_cond_perclos = False
    prev_cond_yawn = False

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
        perclos_val = 0.0
        pitch = yaw = roll = 0.0
        phone_prob = 0.0

        if results.multi_face_landmarks:
            lost_frames = 0

            face_landmarks = results.multi_face_landmarks[0].landmark
            pts = np.array([[lm.x * w, lm.y * h] for lm in face_landmarks])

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

            eye_closed_flag = 1 if ear_val < args.ear_thr else 0
            perclos_flags.append(eye_closed_flag)
            if len(perclos_flags) > 0:
                perclos_val = float(sum(perclos_flags)) / len(perclos_flags)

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

            inp = preprocess_face(face_crop, img_size=128, device=device)
            with torch.no_grad():
                logits = model(inp)
                probs = F.softmax(logits, dim=1)[0].cpu().numpy()
                p_drowsy = float(probs[1])

            prob_hist.append(p_drowsy)
            p_drowsy_smooth = float(np.mean(prob_hist))

            pitch, yaw, roll = estimate_head_pose(pts, w, h)

            if abs(yaw) > args.yaw_thr:
                head_side_frames += 1
            else:
                head_side_frames = max(0, head_side_frames - 1)

            if pitch < args.pitch_down_thr:
                head_down_frames += 1
            else:
                head_down_frames = max(0, head_down_frames - 1)

            cond_head_side = head_side_frames >= args.headpose_frames_thr
            cond_head_down = head_down_frames >= args.headpose_frames_thr

            phone_prob = detect_phone_near_face(frame, (x_min, y_min, x_max, y_max))
            if phone_prob > 0.8:
                phone_frames += 1
            else:
                phone_frames = max(0, phone_frames - 1)
            cond_phone = phone_frames >= args.headpose_frames_thr

            # === Drowsy logic ===
            if ear_val < args.ear_thr:
                closed_frames += 1
            else:
                closed_frames = max(0, closed_frames - 1)

            cond_model = p_drowsy_smooth > args.thr_prob
            cond_eyes = closed_frames >= args.closed_frames_thr
            cond_yawn = mar_val > args.mar_thr
            cond_perclos = (
                len(perclos_flags) == perclos_flags.maxlen
                and perclos_val > args.perclos_thr
            )

            # ===== UPDATE FATIGUE SCORE (ONLY MODEL + EAR + PERCLOS + YAWN) =====
            if cond_model and not prev_cond_model:
                fatigue_score += 20

            if cond_eyes and not prev_cond_eyes:
                fatigue_score += 25

            if cond_perclos and not prev_cond_perclos:
                fatigue_score += 30

            if cond_yawn and not prev_cond_yawn:
                fatigue_score += 15

            # Không dùng head pose để cộng vào fatigue_score nữa
            # Chỉ bổ sung cảnh báo distracted riêng.

            # XẢ điểm khi không còn dấu hiệu chính
            if not (cond_model or cond_eyes or cond_perclos):
                fatigue_score -= 5

            fatigue_score = max(0.0, min(100.0, fatigue_score))

            prev_cond_model = cond_model
            prev_cond_eyes = cond_eyes
            prev_cond_perclos = cond_perclos
            prev_cond_yawn = cond_yawn

            if fatigue_score >= 70:
                cur_state = "DROWSY"
            elif fatigue_score >= 40:
                cur_state = "WARNING"
            else:
                cur_state = "AWAKE"

            state_history.append(cur_state)
            stable_state = majority_state(state_history)

            drowsy = (stable_state == "DROWSY")
            distracted = cond_head_side or cond_head_down
            phone_using = cond_phone

            now = time.time()
            if phone_using:
                status_text = "USING PHONE!"
                color = (255, 0, 0)
                if now - last_beep_time > BEEP_COOLDOWN:
                    beep()
                    last_beep_time = now
            elif drowsy:
                status_text = f"DROWSY ({int(fatigue_score)}/100)"
                color = (0, 0, 255)
                if now - last_beep_time > BEEP_COOLDOWN:
                    beep()
                    last_beep_time = now
            elif distracted:
                if cond_head_down:
                    status_text = "HEAD DOWN / NOT LOOKING ROAD"
                else:
                    status_text = "LOOKING AWAY FROM ROAD"
                color = (0, 140, 255)
                if now - last_beep_time > BEEP_COOLDOWN:
                    beep()
                    last_beep_time = now
            else:
                status_text = f"AWAKE ({int(fatigue_score)}/100)"
                color = (0, 255, 0)

            cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), color, 2)

        else:
            lost_frames += 1
            if lost_frames > args.lost_thr:
                status_text = "NO FACE / HEAD DOWN?"
                color = (0, 165, 255)
                now = time.time()
                if now - last_beep_time > BEEP_COOLDOWN:
                    beep()
                    last_beep_time = now
            else:
                status_text = "SEARCHING FACE..."
                color = (255, 255, 0)

        # ===== Overlay =====
        cv2.putText(frame, f"Status: {status_text}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        cv2.putText(frame, f"p_drowsy(smooth): {p_drowsy_smooth:.2f}",
                    (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 2)

        cv2.putText(frame, f"Fatigue Score: {fatigue_score:.1f}/100",
                    (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 2)

        if args.show_ear:
            cv2.putText(frame, f"EAR: {ear_val:.3f}", (10, 120),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(frame, f"MAR: {mar_val:.3f}", (10, 150),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(frame, f"PERCLOS: {perclos_val:.2f}", (10, 180),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(frame, f"closed_frames: {closed_frames}", (10, 210),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        if args.show_pose:
            cv2.putText(frame, f"Pitch: {pitch:.1f}", (10, 240),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 255, 200), 2)
            cv2.putText(frame, f"Yaw: {yaw:.1f}", (10, 270),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 255, 200), 2)
            cv2.putText(frame, f"Roll: {roll:.1f}", (10, 300),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 255, 200), 2)

        cv2.imshow("DMS Realtime - MobileNetV3", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
