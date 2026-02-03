import cv2
import numpy as np
import mediapipe as mp
import time
import winsound
from collections import deque

# =========================
# CẤU HÌNH CHUNG
# =========================
EST_FPS = 30           # ước lượng FPS webcam (đủ tốt cho logic)
CALIB_SECONDS = 12     # thời gian calibration (càng lâu càng ổn định)

# Mức cảnh báo (bảo thủ - C)
CLOSE_EYE_LVL1_SEC = 2.0   # WARNING nếu nhắm mắt > 2s
CLOSE_EYE_LVL2_SEC = 3.0   # DROWSY nếu nhắm mắt > 3s
PERCLOS_LVL1 = 0.40        # WARNING nếu PERCLOS > 40%
PERCLOS_LVL2 = 0.50        # DROWSY nếu PERCLOS > 50%

HEAD_DEV_DEG = 15.0        # lệch pitch/roll bao nhiêu độ thì tính là gật gù/nghiêng
YAWN_RATE_LVL1 = 0.05      # tỉ lệ frame ngáp trong 60s (5%)
YAWN_RATE_LVL2 = 0.10      # 10%

# =========================
# LANDMARK INDEXES
# =========================
# Giữ EAR 6 điểm đã ổn, không phức tạp hoá
LEFT_EYE  = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]
# MAR dùng 8 điểm quanh miệng cho ổn định hơn
MOUTH_IDX = [13, 14, 78, 308, 82, 312, 87, 317]

# =========================
# HÀM TÍNH EAR / MAR / HEAD
# =========================
def dist(a, b):
    return np.linalg.norm(a - b)

def calc_EAR(pts):
    """
    pts: mảng (6,2) điểm quanh 1 mắt
    """
    A = dist(pts[1], pts[5])
    B = dist(pts[2], pts[4])
    C = dist(pts[0], pts[3]) + 1e-6
    return (A + B) / (2.0 * C)

def calc_MAR(pts8):
    """
    pts8: 8 điểm quanh miệng
    Lấy vertical lớn nhất / horizontal lớn nhất
    """
    # mid top/bottom
    top = pts8[0]
    bot = pts8[1]
    # left/right corners
    left = pts8[2]
    right = pts8[3]

    vert = dist(top, bot)
    horiz = dist(left, right) + 1e-6
    return vert / horiz

def calc_head_orientation(pts):
    """
    Sử dụng vector mũi-cằm (dọc) và hai mắt (ngang)
    để ước lượng pitch & roll (tương đối, không cần tuyệt đối)
    """
    nose = pts[1]
    chin = pts[152]
    left_eye_outer = pts[33]
    right_eye_outer = pts[263]

    # vector dọc (nose -> chin)
    v = chin - nose
    # vector ngang (mắt trái -> mắt phải)
    h = right_eye_outer - left_eye_outer

    # pitch: góc cúi/ngửa (dựa trên vector dọc)
    pitch = np.degrees(np.arctan2(v[1], abs(v[0]) + 1e-6))
    # roll: nghiêng trái/phải (dựa trên vector ngang)
    roll = np.degrees(np.arctan2(h[1], h[0] + 1e-6))

    return pitch, roll

# =========================
# PERCLOS
# =========================
class Perclos:
    def __init__(self, window_seconds=60, fps=30):
        self.win = deque(maxlen=int(window_seconds * fps))

    def update(self, eye_closed: bool) -> float:
        self.win.append(1 if eye_closed else 0)
        if not self.win:
            return 0.0
        return sum(self.win) / len(self.win)

# =========================
# CALIBRATION
# =========================
def run_calibration(cap, face_mesh, seconds=CALIB_SECONDS):
    print(f"=== CALIBRATION {seconds}s: nhìn thẳng, mở mắt bình thường, KHÔNG ngáp, KHÔNG gật gù ===")
    time.sleep(1)

    ear_list = []
    mar_list = []
    pitch_list = []
    roll_list = []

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
            mouth_pts = pts[MOUTH_IDX]

            ear = (calc_EAR(left) + calc_EAR(right)) / 2.0
            mar = calc_MAR(mouth_pts)
            pitch, roll = calc_head_orientation(pts)

            ear_list.append(ear)
            mar_list.append(mar)
            pitch_list.append(pitch)
            roll_list.append(roll)

            cv2.putText(frame, "CALIBRATING...", (40, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 255), 3)
        else:
            cv2.putText(frame, "FACE LOST DURING CALIB", (40, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 255), 3)

        cv2.imshow("DMS", frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break
        if time.time() - start > seconds:
            break

    if len(ear_list) < 30:
        print("⚠ Calibration ít frame, dùng ngưỡng mặc định thận trọng.")
        EAR_THR = 0.22
        MAR_THR = 0.3
        PITCH_BASE = 0.0
        ROLL_BASE = 0.0
    else:
        ear_arr = np.array(ear_list)
        mar_arr = np.array(mar_list)
        pitch_arr = np.array(pitch_list)
        roll_arr = np.array(roll_list)

        # dùng median cho bền hơn mean
        EAR_THR = np.median(ear_arr) * 0.8
        MAR_THR = max(0.25, np.median(mar_arr) * 1.8)
        PITCH_BASE = np.median(pitch_arr)
        ROLL_BASE  = np.median(roll_arr)

    print("\n=== CALIBRATION DONE ===")
    print(f"EAR_thresh   = {EAR_THR:.3f}")
    print(f"MAR_thresh   = {MAR_THR:.3f}")
    print(f"Pitch_base   = {PITCH_BASE:.3f}")
    print(f"Roll_base    = {ROLL_BASE:.3f}")

    return EAR_THR, MAR_THR, PITCH_BASE, ROLL_BASE

# =========================
# BEEP
# =========================
def beep(level=2):
    # level 1: nhẹ, level 2: mạnh
    if level == 1:
        winsound.Beep(1000, 250)
    else:
        winsound.Beep(1500, 500)

# =========================
# MAIN MONITORING
# =========================
def run_monitoring(EAR_T, MAR_T, PITCH_BASE, ROLL_BASE):
    cap = cv2.VideoCapture(0)
    mp_face = mp.solutions.face_mesh
    face_mesh = mp_face.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

    # PERCLOS (60s)
    P = Perclos(window_seconds=60, fps=EST_FPS)

    # Đếm chuỗi nhắm mắt & head down
    consec_eye_closed = 0
    consec_head_down = 0

    # Cửa sổ ngáp (60s)
    yawn_win = deque(maxlen=int(60 * EST_FPS))

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = face_mesh.process(rgb)

        if not res.multi_face_landmarks:
            cv2.putText(frame, "FACE LOST", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 255), 3)
            cv2.imshow("DMS", frame)
            if cv2.waitKey(1) & 0xFF == 27:
                break
            continue

        lm = res.multi_face_landmarks[0].landmark
        pts = np.array([[p.x * w, p.y * h] for p in lm])

        left  = pts[LEFT_EYE]
        right = pts[RIGHT_EYE]
        mouth_pts = pts[MOUTH_IDX]

        EAR = (calc_EAR(left) + calc_EAR(right)) / 2.0
        MAR = calc_MAR(mouth_pts)
        pitch, roll = calc_head_orientation(pts)

        # ====== Điều kiện cơ bản ======
        eye_closed = EAR < EAR_T
        yawn = MAR > MAR_T
        head_down = (pitch - PITCH_BASE) > HEAD_DEV_DEG or abs(roll - ROLL_BASE) > HEAD_DEV_DEG

        # Cập nhật chuỗi frame
        if eye_closed:
            consec_eye_closed += 1
        else:
            consec_eye_closed = 0

        if head_down:
            consec_head_down += 1
        else:
            consec_head_down = 0

        # Cập nhật PERCLOS & ngáp
        perc = P.update(eye_closed)
        yawn_win.append(1 if yawn else 0)
        yawn_rate = sum(yawn_win) / len(yawn_win) if yawn_win else 0.0

        # =======================
        # QUYẾT ĐỊNH CẢNH BÁO
        # =======================
        level2 = False
        level1 = False

        # Nhắm mắt rất lâu
        if consec_eye_closed >= int(EST_FPS * CLOSE_EYE_LVL2_SEC):
            level2 = True
        # PERCLOS rất cao
        elif perc >= PERCLOS_LVL2:
            level2 = True
        # Nhắm mắt khá lâu + head_down + PERCLOS cao vừa
        elif consec_eye_closed >= int(EST_FPS * CLOSE_EYE_LVL1_SEC) and \
             (head_down or perc >= PERCLOS_LVL1 or yawn_rate >= YAWN_RATE_LVL2):
            level2 = True
        else:
            # WARNING điều kiện nhẹ hơn
            if consec_eye_closed >= int(EST_FPS * CLOSE_EYE_LVL1_SEC):
                level1 = True
            elif perc >= PERCLOS_LVL1:
                level1 = True
            elif (yawn_rate >= YAWN_RATE_LVL1 and head_down):
                level1 = True
            elif consec_head_down >= int(EST_FPS * 2.0):  # cúi đầu >2s
                level1 = True

        # =======================
        # HIỂN THỊ & BEEP
        # =======================
        if level2:
            cv2.putText(frame, "DROWSY!!! (LEVEL 2)", (20, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
            beep(level=2)
        elif level1:
            cv2.putText(frame, "WARNING (LEVEL 1)", (20, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 3)
            beep(level=1)
        else:
            cv2.putText(frame, "OK", (20, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 3)

        # Debug info
        cv2.putText(frame, f"EAR:{EAR:.3f}  TH:{EAR_T:.3f}", (10, h-100),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        cv2.putText(frame, f"MAR:{MAR:.3f}  TH:{MAR_T:.3f}", (10, h-80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        cv2.putText(frame, f"Pitch:{pitch:.1f}  Roll:{roll:.1f}", (10, h-60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(frame, f"PERCLOS:{perc:.2f}  YawnRate:{yawn_rate:.2f}", (10, h-40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 255, 200), 2)
        cv2.putText(frame, f"EyeClosedFrames:{consec_eye_closed}", (10, h-20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 255), 2)

        cv2.imshow("DMS", frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()

# =========================
# MAIN
# =========================
if __name__ == "__main__":
    cap = cv2.VideoCapture(0)
    mp_face = mp.solutions.face_mesh
    face_mesh = mp_face.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

    EAR_T, MAR_T, PITCH_BASE, ROLL_BASE = run_calibration(cap, face_mesh, seconds=CALIB_SECONDS)

    # Sau calibration, mở lại camera cho sạch buffer
    cap.release()
    cv2.destroyAllWindows()

    run_monitoring(EAR_T, MAR_T, PITCH_BASE, ROLL_BASE)
import cv2
import numpy as np
import mediapipe as mp
import time
import winsound
from collections import deque

# =========================
# CẤU HÌNH CHUNG
# =========================
EST_FPS = 30           # ước lượng FPS webcam (đủ tốt cho logic)
CALIB_SECONDS = 12     # thời gian calibration (càng lâu càng ổn định)

# Mức cảnh báo (bảo thủ - C)
CLOSE_EYE_LVL1_SEC = 2.0   # WARNING nếu nhắm mắt > 2s
CLOSE_EYE_LVL2_SEC = 3.0   # DROWSY nếu nhắm mắt > 3s
PERCLOS_LVL1 = 0.40        # WARNING nếu PERCLOS > 40%
PERCLOS_LVL2 = 0.50        # DROWSY nếu PERCLOS > 50%

HEAD_DEV_DEG = 15.0        # lệch pitch/roll bao nhiêu độ thì tính là gật gù/nghiêng
YAWN_RATE_LVL1 = 0.05      # tỉ lệ frame ngáp trong 60s (5%)
YAWN_RATE_LVL2 = 0.10      # 10%

# =========================
# LANDMARK INDEXES
# =========================
# Giữ EAR 6 điểm đã ổn, không phức tạp hoá
LEFT_EYE  = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]
# MAR dùng 8 điểm quanh miệng cho ổn định hơn
MOUTH_IDX = [13, 14, 78, 308, 82, 312, 87, 317]

# =========================
# HÀM TÍNH EAR / MAR / HEAD
# =========================
def dist(a, b):
    return np.linalg.norm(a - b)

def calc_EAR(pts):
    """
    pts: mảng (6,2) điểm quanh 1 mắt
    """
    A = dist(pts[1], pts[5])
    B = dist(pts[2], pts[4])
    C = dist(pts[0], pts[3]) + 1e-6
    return (A + B) / (2.0 * C)

def calc_MAR(pts8):
    """
    pts8: 8 điểm quanh miệng
    Lấy vertical lớn nhất / horizontal lớn nhất
    """
    # mid top/bottom
    top = pts8[0]
    bot = pts8[1]
    # left/right corners
    left = pts8[2]
    right = pts8[3]

    vert = dist(top, bot)
    horiz = dist(left, right) + 1e-6
    return vert / horiz

def calc_head_orientation(pts):
    """
    Sử dụng vector mũi-cằm (dọc) và hai mắt (ngang)
    để ước lượng pitch & roll (tương đối, không cần tuyệt đối)
    """
    nose = pts[1]
    chin = pts[152]
    left_eye_outer = pts[33]
    right_eye_outer = pts[263]

    # vector dọc (nose -> chin)
    v = chin - nose
    # vector ngang (mắt trái -> mắt phải)
    h = right_eye_outer - left_eye_outer

    # pitch: góc cúi/ngửa (dựa trên vector dọc)
    pitch = np.degrees(np.arctan2(v[1], abs(v[0]) + 1e-6))
    # roll: nghiêng trái/phải (dựa trên vector ngang)
    roll = np.degrees(np.arctan2(h[1], h[0] + 1e-6))

    return pitch, roll

# =========================
# PERCLOS
# =========================
class Perclos:
    def __init__(self, window_seconds=60, fps=30):
        self.win = deque(maxlen=int(window_seconds * fps))

    def update(self, eye_closed: bool) -> float:
        self.win.append(1 if eye_closed else 0)
        if not self.win:
            return 0.0
        return sum(self.win) / len(self.win)

# =========================
# CALIBRATION
# =========================
def run_calibration(cap, face_mesh, seconds=CALIB_SECONDS):
    print(f"=== CALIBRATION {seconds}s: nhìn thẳng, mở mắt bình thường, KHÔNG ngáp, KHÔNG gật gù ===")
    time.sleep(1)

    ear_list = []
    mar_list = []
    pitch_list = []
    roll_list = []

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
            mouth_pts = pts[MOUTH_IDX]

            ear = (calc_EAR(left) + calc_EAR(right)) / 2.0
            mar = calc_MAR(mouth_pts)
            pitch, roll = calc_head_orientation(pts)

            ear_list.append(ear)
            mar_list.append(mar)
            pitch_list.append(pitch)
            roll_list.append(roll)

            cv2.putText(frame, "CALIBRATING...", (40, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 255), 3)
        else:
            cv2.putText(frame, "FACE LOST DURING CALIB", (40, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 255), 3)

        cv2.imshow("DMS", frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break
        if time.time() - start > seconds:
            break

    if len(ear_list) < 30:
        print("⚠ Calibration ít frame, dùng ngưỡng mặc định thận trọng.")
        EAR_THR = 0.22
        MAR_THR = 0.3
        PITCH_BASE = 0.0
        ROLL_BASE = 0.0
    else:
        ear_arr = np.array(ear_list)
        mar_arr = np.array(mar_list)
        pitch_arr = np.array(pitch_list)
        roll_arr = np.array(roll_list)

        # dùng median cho bền hơn mean
        EAR_THR = np.median(ear_arr) * 0.8
        MAR_THR = max(0.25, np.median(mar_arr) * 1.8)
        PITCH_BASE = np.median(pitch_arr)
        ROLL_BASE  = np.median(roll_arr)

    print("\n=== CALIBRATION DONE ===")
    print(f"EAR_thresh   = {EAR_THR:.3f}")
    print(f"MAR_thresh   = {MAR_THR:.3f}")
    print(f"Pitch_base   = {PITCH_BASE:.3f}")
    print(f"Roll_base    = {ROLL_BASE:.3f}")

    return EAR_THR, MAR_THR, PITCH_BASE, ROLL_BASE

# =========================
# BEEP
# =========================
def beep(level=2):
    # level 1: nhẹ, level 2: mạnh
    if level == 1:
        winsound.Beep(1000, 250)
    else:
        winsound.Beep(1500, 500)

# =========================
# MAIN MONITORING
# =========================
def run_monitoring(EAR_T, MAR_T, PITCH_BASE, ROLL_BASE):
    cap = cv2.VideoCapture(0)
    mp_face = mp.solutions.face_mesh
    face_mesh = mp_face.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

    # PERCLOS (60s)
    P = Perclos(window_seconds=60, fps=EST_FPS)

    # Đếm chuỗi nhắm mắt & head down
    consec_eye_closed = 0
    consec_head_down = 0

    # Cửa sổ ngáp (60s)
    yawn_win = deque(maxlen=int(60 * EST_FPS))

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = face_mesh.process(rgb)

        if not res.multi_face_landmarks:
            cv2.putText(frame, "FACE LOST", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 255), 3)
            cv2.imshow("DMS", frame)
            if cv2.waitKey(1) & 0xFF == 27:
                break
            continue

        lm = res.multi_face_landmarks[0].landmark
        pts = np.array([[p.x * w, p.y * h] for p in lm])

        left  = pts[LEFT_EYE]
        right = pts[RIGHT_EYE]
        mouth_pts = pts[MOUTH_IDX]

        EAR = (calc_EAR(left) + calc_EAR(right)) / 2.0
        MAR = calc_MAR(mouth_pts)
        pitch, roll = calc_head_orientation(pts)

        # ====== Điều kiện cơ bản ======
        eye_closed = EAR < EAR_T
        yawn = MAR > MAR_T
        head_down = (pitch - PITCH_BASE) > HEAD_DEV_DEG or abs(roll - ROLL_BASE) > HEAD_DEV_DEG

        # Cập nhật chuỗi frame
        if eye_closed:
            consec_eye_closed += 1
        else:
            consec_eye_closed = 0

        if head_down:
            consec_head_down += 1
        else:
            consec_head_down = 0

        # Cập nhật PERCLOS & ngáp
        perc = P.update(eye_closed)
        yawn_win.append(1 if yawn else 0)
        yawn_rate = sum(yawn_win) / len(yawn_win) if yawn_win else 0.0

        # =======================
        # QUYẾT ĐỊNH CẢNH BÁO
        # =======================
        level2 = False
        level1 = False

        # Nhắm mắt rất lâu
        if consec_eye_closed >= int(EST_FPS * CLOSE_EYE_LVL2_SEC):
            level2 = True
        # PERCLOS rất cao
        elif perc >= PERCLOS_LVL2:
            level2 = True
        # Nhắm mắt khá lâu + head_down + PERCLOS cao vừa
        elif consec_eye_closed >= int(EST_FPS * CLOSE_EYE_LVL1_SEC) and \
             (head_down or perc >= PERCLOS_LVL1 or yawn_rate >= YAWN_RATE_LVL2):
            level2 = True
        else:
            # WARNING điều kiện nhẹ hơn
            if consec_eye_closed >= int(EST_FPS * CLOSE_EYE_LVL1_SEC):
                level1 = True
            elif perc >= PERCLOS_LVL1:
                level1 = True
            elif (yawn_rate >= YAWN_RATE_LVL1 and head_down):
                level1 = True
            elif consec_head_down >= int(EST_FPS * 2.0):  # cúi đầu >2s
                level1 = True

        # =======================
        # HIỂN THỊ & BEEP
        # =======================
        if level2:
            cv2.putText(frame, "DROWSY!!! (LEVEL 2)", (20, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
            beep(level=2)
        elif level1:
            cv2.putText(frame, "WARNING (LEVEL 1)", (20, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 3)
            beep(level=1)
        else:
            cv2.putText(frame, "OK", (20, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 3)

        # Debug info
        cv2.putText(frame, f"EAR:{EAR:.3f}  TH:{EAR_T:.3f}", (10, h-100),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        cv2.putText(frame, f"MAR:{MAR:.3f}  TH:{MAR_T:.3f}", (10, h-80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        cv2.putText(frame, f"Pitch:{pitch:.1f}  Roll:{roll:.1f}", (10, h-60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(frame, f"PERCLOS:{perc:.2f}  YawnRate:{yawn_rate:.2f}", (10, h-40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 255, 200), 2)
        cv2.putText(frame, f"EyeClosedFrames:{consec_eye_closed}", (10, h-20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 255), 2)

        cv2.imshow("DMS", frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()

# =========================
# MAIN
# =========================
if __name__ == "__main__":
    cap = cv2.VideoCapture(0)
    mp_face = mp.solutions.face_mesh
    face_mesh = mp_face.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

    EAR_T, MAR_T, PITCH_BASE, ROLL_BASE = run_calibration(cap, face_mesh, seconds=CALIB_SECONDS)

    # Sau calibration, mở lại camera cho sạch buffer
    cap.release()
    cv2.destroyAllWindows()

    run_monitoring(EAR_T, MAR_T, PITCH_BASE, ROLL_BASE)
