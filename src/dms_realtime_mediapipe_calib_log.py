# dms_realtime_mediapipe_calib_log.py
# Realtime Driver Drowsiness Detection using MediaPipe FaceMesh + Calibration + Logging
# Chạy: python dms_realtime_mediapipe_calib_log.py --cam 0
# ESC để thoát.

import cv2
import time
import math
import csv
import os
from datetime import datetime
from collections import deque
import argparse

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


# ===== Tham số mặc định =====
CALIB_DURATION_SEC = 5.0   # thời gian calibration
CALIB_MIN_FRAMES   = 80    # cần đủ số frame thì mới tin được

SMOOTH_WINDOW = 5          # làm mượt EAR/MAR/Yaw/Pitch

PERCLOS_WINDOW_SEC = 30.0  # cửa sổ PERCLOS (giây)
PERCLOS_THRESH     = 0.4   # >40% thời gian mắt nhắm

FAST_CLOSED_SEC    = 2.0   # nhắm mắt liên tục >2s thì cảnh báo

# Giới hạn min/max cho ngưỡng sau calib để tránh ngưỡng "kỳ lạ"
EAR_MIN_THR = 0.15
EAR_MAX_THR = 0.3
MAR_MIN_THR = 0.5
MAR_MAX_THR = 0.9


# ===== MediaPipe FaceMesh =====
import mediapipe as mp
mp_face_mesh = mp.solutions.face_mesh

# Indices mắt & miệng trong FaceMesh
LEFT_EYE_IDXS  = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_IDXS = [362, 385, 387, 263, 373, 380]
MOUTH_IDXS     = [61, 81, 311, 291, 13, 14]

# Một số điểm tham chiếu mặt (ước lượng yaw/pitch)
NOSE_TIP = 1
CHIN     = 152
LEFT_EAR = 234
RIGHT_EAR = 454
FOREHEAD = 10


# ===== Hàm tính toán =====
def euclidean_dist(p1, p2):
    return math.dist(p1, p2)


def aspect_ratio_eye(landmarks, eye_idxs):
    # eye_idxs: 6 điểm theo thứ tự:
    # [left, top-left, top-right, right, bottom-right, bottom-left]
    p = [landmarks[i] for i in eye_idxs]
    # ngang
    horiz = euclidean_dist(p[0], p[3])
    # dọc
    vert1 = euclidean_dist(p[1], p[5])
    vert2 = euclidean_dist(p[2], p[4])
    ear = (vert1 + vert2) / (2.0 * horiz + 1e-6)
    return ear


def aspect_ratio_mouth(landmarks):
    # dùng 6 điểm: 2 khóe miệng, 2 điểm môi trên, 2 điểm môi dưới
    p = [landmarks[i] for i in MOUTH_IDXS]
    horiz = euclidean_dist(p[0], p[2])  # 61-311
    vert1 = euclidean_dist(p[1], p[3])  # 81-291
    vert2 = euclidean_dist(p[4], p[5])  # 13-14 (trên-dưới giữa)
    mar = (vert1 + vert2) / (2.0 * horiz + 1e-6)
    return mar


def head_pose_yaw_pitch(landmarks):
    """
    Tính gần đúng yaw/pitch từ các điểm 2D, đơn vị: độ.
    Không phải head pose chuẩn 3D nhưng đủ để phát hiện quay đầu/gục.
    """
    nose = landmarks[NOSE_TIP]
    chin = landmarks[CHIN]
    l_ear = landmarks[LEFT_EAR]
    r_ear = landmarks[RIGHT_EAR]
    forehead = landmarks[FOREHEAD]

    # kích thước "rộng/cao" mặt
    face_width = euclidean_dist(l_ear, r_ear)
    face_height = euclidean_dist(forehead, chin)

    # yaw ~ mũi lệch khỏi trung tâm 2 tai
    mid_ears = ((l_ear[0] + r_ear[0]) / 2.0, (l_ear[1] + r_ear[1]) / 2.0)
    yaw_norm = (nose[0] - mid_ears[0]) / (face_width + 1e-6)
    yaw_deg = yaw_norm * 90.0  # scale tương đối

    # pitch ~ trục từ trán đến cằm so với thẳng đứng
    dy = chin[1] - forehead[1]
    dx = chin[0] - forehead[0]
    angle_rad = math.atan2(dy, dx)
    # so với trục dọc (pi/2)
    pitch_deg = (angle_rad - math.pi/2.0) * 180.0 / math.pi

    return yaw_deg, pitch_deg


def smooth_append(deq, value, maxlen):
    deq.append(value)
    if len(deq) > maxlen:
        deq.popleft()
    return sum(deq) / len(deq)


# ===== Hàm tạo logger CSV =====
def create_logger():
    os.makedirs("logs", exist_ok=True)
    fname = "logs/dms_log_{}.csv".format(datetime.now().strftime("%Y%m%d_%H%M%S"))
    f = open(fname, "w", newline="", encoding="utf-8")
    writer = csv.writer(f)
    writer.writerow([
        "time",
        "EAR", "MAR",
        "Yaw_deg", "Pitch_deg",
        "PERCLOS",
        "eyes_closed",
        "yawn",
        "head_move",
        "state"
    ])
    return f, writer, fname


# ===== Main =====
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cam", type=int, default=0, help="Chỉ số camera (0, 1, ...)")
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.cam)
    if not cap.isOpened():
        print("Không mở được camera, kiểm tra lại --cam hoặc driver.")
        return

    # Ước lượng FPS để quy đổi thời gian
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 25.0
    fast_closed_frames = int(FAST_CLOSED_SEC * fps)
    perclos_window_frames = int(PERCLOS_WINDOW_SEC * fps)

    # Logger
    log_file, log_writer, log_name = create_logger()
    print("Đang ghi log vào:", log_name)

    # Trạng thái
    phase = "CALIB"  # CALIB -> RUN

    calib_start_time = time.time()
    calib_ear = []
    calib_mar = []
    calib_yaw = []
    calib_pitch = []

    ear_thr = 0.2
    mar_thr = 0.6
    yaw_thr = 25.0
    pitch_thr = 15.0

    # Smoothing deque
    ear_deq = deque()
    mar_deq = deque()
    yaw_deq = deque()
    pitch_deq = deque()

    # PERCLOS deque: lưu 1 nếu mắt nhắm, 0 nếu mở
    perclos_deq = deque()

    closed_frames_counter = 0
    last_alarm_time = 0

    # ==== Khởi tạo MediaPipe FaceMesh ====
    with mp_face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.5
    ) as face_mesh:

        while True:
            ret, frame = cap.read()
            if not ret:
                print("Không đọc được frame từ camera.")
                break

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w = frame.shape[:2]

            results = face_mesh.process(frame_rgb)

            ear = None
            mar = None
            yaw_deg = None
            pitch_deg = None

            eyes_closed = False
            yawn = False
            head_move = False

            if results.multi_face_landmarks:
                face_lm = results.multi_face_landmarks[0]
                # convert sang list (x,y) pixel
                landmarks = []
                for lm in face_lm.landmark:
                    x = int(lm.x * w)
                    y = int(lm.y * h)
                    landmarks.append((x, y))

                ear_l = aspect_ratio_eye(landmarks, LEFT_EYE_IDXS)
                ear_r = aspect_ratio_eye(landmarks, RIGHT_EYE_IDXS)
                ear_raw = (ear_l + ear_r) / 2.0

                mar_raw = aspect_ratio_mouth(landmarks)
                yaw_raw, pitch_raw = head_pose_yaw_pitch(landmarks)

                # smoothing
                ear = smooth_append(ear_deq, ear_raw, SMOOTH_WINDOW)
                mar = smooth_append(mar_deq, mar_raw, SMOOTH_WINDOW)
                yaw_deg = smooth_append(yaw_deq, yaw_raw, SMOOTH_WINDOW)
                pitch_deg = smooth_append(pitch_deq, pitch_raw, SMOOTH_WINDOW)

                # Vẽ nhanh vài điểm (mũi, trán, cằm) để bạn thấy face mesh đang bám
                for idx in [NOSE_TIP, FOREHEAD, CHIN]:
                    cv2.circle(frame, landmarks[idx], 2, (0, 255, 0), -1)

                # ==== PHA CALIBRATION ====
                if phase == "CALIB":
                    now = time.time()
                    elapsed = now - calib_start_time

                    calib_ear.append(ear)
                    calib_mar.append(mar)
                    calib_yaw.append(abs(yaw_deg))
                    calib_pitch.append(abs(pitch_deg))

                    # overlay
                    cv2.putText(frame,
                                "CALIBRATING... Nhin thang, mo mat binh thuong",
                                (20, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                    cv2.putText(frame,
                                f"Thoi gian: {elapsed:0.1f} / {CALIB_DURATION_SEC}s",
                                (20, 60),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

                    if elapsed >= CALIB_DURATION_SEC and len(calib_ear) >= CALIB_MIN_FRAMES:
                        # Tính ngưỡng từ median cho an toàn
                        import statistics
                        base_ear = statistics.median(calib_ear)
                        base_mar = statistics.median(calib_mar)
                        base_yaw = statistics.median(calib_yaw)
                        base_pitch = statistics.median(calib_pitch)

                        ear_thr = max(EAR_MIN_THR, min(EAR_MAX_THR, base_ear - 0.08))
                        mar_thr = base_mar + 0.25   # tăng độ an toàn

                        # yaw/pitch: cho phép lệch ~10 độ so với tư thế bình thường
                        yaw_thr = max(15.0, base_yaw + 10.0)
                        pitch_thr = max(10.0, base_pitch + 8.0)

                        print("=== Calibration xong ===")
                        print(f"EAR base: {base_ear:.3f} -> thr: {ear_thr:.3f}")
                        print(f"MAR base: {base_mar:.3f} -> thr: {mar_thr:.3f}")
                        print(f"Yaw base: {base_yaw:.1f} -> thr: {yaw_thr:.1f}")
                        print(f"Pitch base: {base_pitch:.1f} -> thr: {pitch_thr:.1f}")

                        phase = "RUN"
                        # reset counter PERCLOS
                        perclos_deq.clear()
                        closed_frames_counter = 0
                        continue

                else:
                    # ===== PHA RUN (phát hiện buồn ngủ) =====
                    eyes_closed = (ear is not None) and (ear < ear_thr)
                    yawn = (mar is not None) and (mar > mar_thr)
                    head_move = ((yaw_deg is not None) and (abs(yaw_deg - base_yaw) > 12)) or \
            ((pitch_deg is not None) and (abs(pitch_deg - base_pitch) > 10))


                    # Cập nhật PERCLOS
                    perclos_deq.append(1 if eyes_closed else 0)
                    if len(perclos_deq) > perclos_window_frames:
                        perclos_deq.popleft()
                    if len(perclos_deq) > 0:
                        perclos = sum(perclos_deq) / len(perclos_deq)
                    else:
                        perclos = 0.0

                    # Đếm số frame mắt nhắm liên tục
                    if eyes_closed:
                        closed_frames_counter += 1
                    else:
                        closed_frames_counter = 0

                    # Quy tắc ra quyết định:
                    # 1) Mắt nhắm liên tục > FAST_CLOSED_SEC
                    # 2) Hoặc PERCLOS cao + thêm 1 tín hiệu khác (ngáp hoặc gục)
                    state = "ALERT"

                    alarm = False
                    reason = ""

                    if closed_frames_counter >= fast_closed_frames:
                        state = "DROWSY (long eye closure)"
                        alarm = True
                        reason = "long_eye_closure"
                    elif perclos >= PERCLOS_THRESH and (yawn or head_move or eyes_closed):
                        state = "DROWSY (high PERCLOS)"
                        alarm = True
                        reason = "perclos"

                    # Cảnh báo âm thanh (chống spam: tối thiểu 3s giữa 2 beep)
                    now = time.time()
                    if alarm and (now - last_alarm_time > 3.0):
                        beep()
                        last_alarm_time = now

                    # Overlay text
                    color = (0, 255, 0) if state == "ALERT" else (0, 0, 255)
                    cv2.putText(frame, f"STATE: {state}",
                                (20, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

                    cv2.putText(frame, f"EAR: {ear:.3f}  thr:{ear_thr:.3f}",
                                (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                    cv2.putText(frame, f"MAR: {mar:.3f}  thr:{mar_thr:.3f}",
                                (20, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                    cv2.putText(frame, f"Yaw: {yaw_deg:.1f}  thr:{yaw_thr:.1f}",
                                (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                    cv2.putText(frame, f"Pitch: {pitch_deg:.1f}  thr:{pitch_thr:.1f}",
                                (20, 135), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                    cv2.putText(frame, f"PERCLOS: {perclos:.2f}",
                                (20, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

                    # Ghi log CSV
                    log_writer.writerow([
                        datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
                        f"{ear:.4f}" if ear is not None else "",
                        f"{mar:.4f}" if mar is not None else "",
                        f"{yaw_deg:.2f}" if yaw_deg is not None else "",
                        f"{pitch_deg:.2f}" if pitch_deg is not None else "",
                        f"{perclos:.4f}",
                        int(eyes_closed),
                        int(yawn),
                        int(head_move),
                        state
                    ])

            else:
                cv2.putText(frame, "Khong thay khuon mat",
                            (20, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            cv2.imshow("DMS Realtime - MediaPipe Calib + Log", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == 27:  # ESC
                break

    cap.release()
    cv2.destroyAllWindows()
    log_file.close()
    print("Thoat. Log da luu tai:", log_name)


if __name__ == "__main__":
    main()
