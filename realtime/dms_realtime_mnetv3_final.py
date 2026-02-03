# dms_realtime_mnetv3_final_ui.py
# Realtime Driver Drowsiness Detection (PHIÊN BẢN HYBRID)
#  - MediaPipe FaceMesh để tìm mặt
#  - CNN + LSTM (cnn_lstm_stream.pth) -> p_drowsy (xác suất buồn ngủ)
#  - EAR / MAR / head-down -> feature rule-based (PERCLOS, ngáp, cúi đầu...)
#  - Kết hợp: fatigue_total = alpha * model + (1 - alpha) * rule
#  - Hysteresis + occlusion + UI tiếng Việt

import cv2
import time
import argparse
from collections import deque

import numpy as np
import torch
import torch.nn.functional as F
import mediapipe as mp
import sys

# ➜ thêm đường dẫn đến thư mục src chứa model_cnn_lstm.py
sys.path.append(r"D:\BCTN\DMS_DriverFatigue\src")
from model_cnn_lstm import CNNLSTMStreaming

# Module tách riêng
from eye_utils import (
    LEFT_EYE,
    RIGHT_EYE,
    MOUTH,
    calc_EAR,
    calc_MAR,
    compute_fatigue_features,
    compute_rule_score,
)
from ui_app import (
    draw_ui,
    STATE_NORMAL,
    STATE_WARNING,
    STATE_ALERT,
)

# ===== CONFIG =====
DEFAULT_MODEL_PATH = r"D:\BCTN\DMS_DriverFatigue\models\cnn_lstm_stream.pth"

# Độ dài chuỗi frame cho CNN+LSTM (giống file train/test)
SEQ_LEN_STREAM = 16

# Cửa sổ feature rule-based (số frame dùng để tính PERCLOS, ngáp, head-down)
FEATURE_WIN_FRAMES = 300  # ~10s nếu 30 FPS

# Hysteresis / head-down / warmup
WARMUP_FRAMES = 30          # 30 frame đầu không cảnh báo
DROWSY_ON_FRAMES = 10       # >=10 frame liên tiếp -> bật ALERT
DROWSY_OFF_FRAMES = 15      # >=15 frame tỉnh -> tắt ALERT
HEAD_DOWN_FRAMES_THR = 10
HEAD_DOWN_Y_OFFSET_RATIO = 0.12

# Occlusion (che mắt / che camera)
OCCLUSION_EAR_THR = 0.08
OCCLUSION_FRAMES_THR = 12

# Ngáp
YAWN_FRAMES_THR = 10

# Kiểm soát FPS & giảm tải FaceMesh
TARGET_FPS = 25          # cố định ~25 FPS
FACE_DETECT_STEP = 1     # =2 nếu muốn nhẹ CPU hơn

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


# ===== Tiền xử lý ảnh cho CNN =====
def preprocess_face(face_img, img_size=128, device="cpu"):
    face_img = cv2.resize(face_img, (img_size, img_size))
    face_img = cv2.GaussianBlur(face_img, (3, 3), 0)
    face_img = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
    face_img = face_img.astype(np.float32) / 255.0
    face_img = np.transpose(face_img, (2, 0, 1))
    tensor = torch.from_numpy(face_img).unsqueeze(0).to(device)  # (1,3,H,W)
    return tensor


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cam", type=int, default=0, help="Index camera")
    parser.add_argument(
        "--video",
        type=str,
        default="",
        help="Duong dan video (neu de trong thi dung camera)",
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default=DEFAULT_MODEL_PATH,
        help="Duong dan model CNN+LSTM .pth",
    )
    parser.add_argument(
        "--win_size",
        type=int,
        default=10,
        help="So frame smoothing p_drowsy",
    )
    parser.add_argument(
        "--thr_prob",
        type=float,
        default=0.75,
        help="Nguong p_drowsy (smooth) de coi la buon ngu",
    )
    parser.add_argument(
        "--show_ear",
        action="store_true",
        help="Hien thi EAR/MAR tren khung hinh",
    )
    parser.add_argument(
        "--ear_thr",
        type=float,
        default=0.19,
        help="Nguong EAR mat nham (khoi tao, se chinh dong)",
    )
    parser.add_argument(
        "--ear_closed_ratio",
        type=float,
        default=0.72,
        help="Ti le EAR_nham = ear_open_baseline * ear_closed_ratio",
    )
    parser.add_argument(
        "--mar_thr",
        type=float,
        default=0.6,
        help="Nguong MAR ngap",
    )
    parser.add_argument(
        "--closed_frames_thr",
        type=int,
        default=18,
        help="So frame mat nham lien tuc de coi la buon ngu",
    )
    parser.add_argument(
        "--lost_thr",
        type=int,
        default=20,
        help="So frame mat mat lien tuc de coi la nguy hiem",
    )
    args = parser.parse_args()

    # ----- Device -----
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Using device: {device}")

    # ----- Load model (CNN + LSTM) -----
    model = CNNLSTMStreaming(
        num_classes=2,
        cnn_embed_dim=128,
        lstm_hidden_dim=128,
        lstm_num_layers=1,
        bidirectional=False,
        pretrained_backbone=False,
    ).to(device)

    ckpt = torch.load(args.model_path, map_location=device)

    if isinstance(ckpt, dict):
        if "state_dict" in ckpt:
            state_dict = ckpt["state_dict"]
        elif "model_state_dict" in ckpt:
            state_dict = ckpt["model_state_dict"]
        else:
            state_dict = ckpt
    else:
        state_dict = ckpt

    model.load_state_dict(state_dict, strict=False)
    model.eval()
    print("[INFO] CNN+LSTM model loaded!")

    # Chuỗi frame cho LSTM
    frame_seq = deque(maxlen=SEQ_LEN_STREAM)

    # ----- MediaPipe FaceMesh -----
    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    # ----- Camera / Video -----
    if args.video:
        print(f"[INFO] Using video file: {args.video}")
        cap = cv2.VideoCapture(args.video)
    else:
        print(f"[INFO] Using camera index: {args.cam}")
        cap = cv2.VideoCapture(args.cam)

    if not cap.isOpened():
        print("[ERROR] Khong mo duoc camera / video")
        return

    # Giảm độ phân giải để MediaPipe nhẹ hơn
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    fps_est = cap.get(cv2.CAP_PROP_FPS)
    if fps_est is None or fps_est <= 1:
        fps_est = 30.0

    # Histories
    prob_hist = deque(maxlen=args.win_size)
    ear_hist = deque(maxlen=25)
    mar_hist = deque(maxlen=15)
    bbox_hist = deque(maxlen=5)

    # Feature window: bool history
    closed_flag_hist = deque(maxlen=FEATURE_WIN_FRAMES)
    yawn_flag_hist = deque(maxlen=FEATURE_WIN_FRAMES)
    head_down_flag_hist = deque(maxlen=FEATURE_WIN_FRAMES)

    closed_frames = 0
    lost_frames = 0

    is_drowsy = False
    drowsy_frames = 0
    awake_frames = 0

    baseline_head_y = None
    head_down_frames = 0

    occlusion_frames = 0
    is_occlusion = False

    ear_open_baseline = None

    yawn_frames = 0

    last_beep_time = 0.0
    BEEP_COOLDOWN = 2.0

    frame_idx = 0

    # BIẾN MỨC MỆT TÍCH LŨY (có quán tính)
    fatigue_score_state = 0.0

    # Theo dõi mất mặt & cache FaceMesh
    face_not_found_count = 0
    last_results = None

    while True:
        t0 = time.time()
        ret, frame = cap.read()
        if not ret:
            print("[INFO] Khong doc duoc frame (het video / loi camera), thoat...")
            break

        frame_idx += 1
        h, w = frame.shape[:2]

        frame_blur = cv2.GaussianBlur(frame, (5, 5), 0)
        rgb = cv2.cvtColor(frame_blur, cv2.COLOR_BGR2RGB)

        # chỉ chạy FaceMesh mỗi FACE_DETECT_STEP frame
        if frame_idx % FACE_DETECT_STEP == 0:
            results = face_mesh.process(rgb)
            last_results = results
        else:
            results = last_results

        status_text = "KHONG THAY MAT"
        p_drowsy_smooth = 0.0
        ear_val = 0.0
        mar_val = 0.0
        state = STATE_NORMAL
        fatigue_score = float(fatigue_score_state)

        # flags cho feature window
        eye_closed_flag = False
        yawn_flag = False
        head_down_flag = False

        if results is not None and results.multi_face_landmarks:
            lost_frames = 0
            face_not_found_count = 0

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

            # ----- Dynamic EAR baseline -----
            if ear_open_baseline is None:
                ear_open_baseline = ear_val
            else:
                if frame_idx > WARMUP_FRAMES and closed_frames < 3:
                    alpha_b = 0.02
                    ear_open_baseline = (
                        (1.0 - alpha_b) * ear_open_baseline + alpha_b * ear_val
                    )

            # EAR threshold động
            if ear_open_baseline is not None:
                ear_thr_dynamic = max(
                    args.ear_thr, ear_open_baseline * args.ear_closed_ratio
                )
            else:
                ear_thr_dynamic = args.ear_thr

            # GLASSES MODE
            glasses_mode = False
            if ear_open_baseline is not None and ear_open_baseline < 0.17:
                glasses_mode = True

            # ===== BBox mặt =====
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

            # ===== HEAD POSITION =====
            y_center = (y_min + y_max) / 2.0
            if baseline_head_y is None:
                baseline_head_y = y_center
            else:
                alpha_h = 0.02
                baseline_head_y = (
                    (1.0 - alpha_h) * baseline_head_y + alpha_h * y_center
                )

            head_down = False
            if baseline_head_y is not None:
                if y_center - baseline_head_y > HEAD_DOWN_Y_OFFSET_RATIO * h:
                    head_down_frames += 1
                else:
                    head_down_frames = max(0, head_down_frames - 1)

                if head_down_frames >= HEAD_DOWN_FRAMES_THR:
                    head_down = True

            head_down_flag = head_down

            # crop mặt
            face_crop = frame[y_min:y_max, x_min:x_max]
            if face_crop.size == 0:
                face_crop = frame

            # ===== Model predict (CNN+LSTM) =====
            inp = preprocess_face(face_crop, img_size=128, device=device)
            frame_seq.append(inp.squeeze(0).cpu())

            p_drowsy = 0.0
            if len(frame_seq) == SEQ_LEN_STREAM:
                x_seq = torch.stack(list(frame_seq), dim=0)  # (T,3,H,W)
                x_seq = x_seq.unsqueeze(0).to(device)        # (1,T,3,H,W)

                with torch.no_grad():
                    out = model(x_seq)

                    if isinstance(out, tuple):
                        logits = out[0]
                    else:
                        logits = out

                    if not torch.is_tensor(logits):
                        logits = torch.as_tensor(logits, device=device)

                    if logits.dim() == 3:   # (B,T,C)
                        logits = logits[:, -1, :]  # lấy frame cuối

                    if logits.dim() > 2:
                        logits = logits.view(-1, logits.size(-1))  # (N,C)

                    if logits.dim() == 1:
                        logits = logits.unsqueeze(0)  # (1,C)

                    probs = F.softmax(logits, dim=-1)  # (B,C)

                    if probs.size(1) >= 2:
                        p_drowsy = float(probs[0, 1].item())
                    else:
                        p_drowsy = float(probs[0, 0].item())

            prob_hist.append(p_drowsy)
            p_drowsy_smooth = float(np.mean(prob_hist)) if len(prob_hist) > 0 else 0.0

            # ===== Logic EAR-based (mắt nhắm) =====
            # Kể cả đeo kính vẫn dùng EAR để bắt NHẮM MẮT LÂU
            if ear_val < ear_thr_dynamic:
                closed_frames += 1
                eye_closed_flag = True
            else:
                closed_frames = max(0, closed_frames - 1)
                eye_closed_flag = False

            # ===== Ngáp =====
            cond_yawn = mar_val > args.mar_thr
            if cond_yawn:
                yawn_frames += 1
                yawn_flag = True
            else:
                yawn_frames = max(0, yawn_frames - 1)
                yawn_flag = False

            is_yawn_strong = yawn_frames >= YAWN_FRAMES_THR

            # ===== Occlusion =====
            if glasses_mode:
                occlusion_candidate = (
                    ear_val < OCCLUSION_EAR_THR * 0.7
                    and p_drowsy_smooth < args.thr_prob * 0.5
                    and not head_down
                )
            else:
                occlusion_candidate = (
                    ear_val < OCCLUSION_EAR_THR
                    and p_drowsy_smooth < args.thr_prob * 0.6
                    and not head_down
                )

            if occlusion_candidate:
                occlusion_frames += 1
            else:
                occlusion_frames = max(0, occlusion_frames - 1)

            if occlusion_frames >= OCCLUSION_FRAMES_THR:
                is_occlusion = True
            else:
                if occlusion_frames == 0:
                    is_occlusion = False

            # ===== Điều kiện model / mắt / đầu =====
            cond_model = p_drowsy_smooth > args.thr_prob
            cond_eyes = closed_frames >= args.closed_frames_thr
            cond_head_down = head_down
            cond_yawn_strong = is_yawn_strong

            # ===== PHÂN LOẠI BUỒN NGỦ (hard/soft) =====
            if not is_occlusion:
                if glasses_mode:
                    hard_drowsy = cond_head_down
                    soft_drowsy = cond_model and cond_yawn_strong
                else:
                    hard_drowsy = (
                        (cond_eyes and cond_model) or
                        (cond_head_down and (cond_model or cond_eyes))
                    )
                    soft_drowsy = cond_model and (cond_eyes or cond_yawn_strong)
            else:
                hard_drowsy = False
                soft_drowsy = False

            # ===== HYSTERESIS is_drowsy =====
            if hard_drowsy or soft_drowsy:
                drowsy_frames += 1
                awake_frames = 0
            else:
                awake_frames += 1
                drowsy_frames = 0

            if frame_idx <= WARMUP_FRAMES:
                is_drowsy = False
                drowsy_frames = 0
                awake_frames = 0
            else:
                if not is_drowsy and drowsy_frames >= DROWSY_ON_FRAMES:
                    is_drowsy = True
                if is_drowsy and awake_frames >= DROWSY_OFF_FRAMES:
                    is_drowsy = False

            # vẽ bbox tạm, màu sẽ set sau theo state
            color = (0, 255, 0)
            cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), color, 2)

        else:
            # không thấy mặt
            lost_frames += 1
            face_not_found_count += 1

            closed_frames = 0
            head_down_frames = 0
            occlusion_frames = 0
            is_occlusion = False
            yawn_frames = 0
            head_down_flag = False
            eye_closed_flag = False
            yawn_flag = False

            if lost_frames > args.lost_thr:
                status_text = "MAT MAT / CO THE GUC HOAC CHE KHUAT"
                color = (0, 165, 255)
                state = STATE_ALERT
                now = time.time()
                if now - last_beep_time > BEEP_COOLDOWN and frame_idx > WARMUP_FRAMES:
                    beep()
                    last_beep_time = now
            else:
                status_text = "DANG TIM MAT..."
                color = (255, 255, 0)
                state = STATE_WARNING

            # Nếu mất mặt quá lâu thì reset 1 số trạng thái
            if face_not_found_count > 10:
                drowsy_frames = 0
                awake_frames = 0
                is_drowsy = False

        # ===== CẬP NHẬT FEATURE WINDOW =====
        closed_flag_hist.append(bool(eye_closed_flag))
        yawn_flag_hist.append(bool(yawn_flag))
        head_down_flag_hist.append(bool(head_down_flag))

        # ===== TÍNH FEATURE RULE-BASED VÀ FATIGUE SCORE (thô) =====
        feat = compute_fatigue_features(
            closed_flag_hist,
            yawn_flag_hist,
            head_down_flag_hist,
            fps_est=fps_est,
        )
        fatigue_rule = compute_rule_score(feat)
        fatigue_model = p_drowsy_smooth * 100.0

        # Kết hợp: nếu đeo kính -> tin rule hơn; ngược lại tin model hơn
        if results is not None and getattr(results, "multi_face_landmarks", None) and not is_occlusion:
            if 'glasses_mode' in locals() and glasses_mode:
                alpha = 0.4
            else:
                alpha = 0.6
        else:
            alpha = 0.5

        # Nếu rule-based KHÔNG có dấu hiệu mệt rõ → giảm mạnh ảnh hưởng model
        if (
            feat["PERCLOS"] < 0.2 and
            feat["LongestClosureSec"] < 0.8 and
            feat["HeadDownRatio"] < 0.2 and
            feat["NumYawn"] == 0
        ):
            fatigue_total = 0.25 * fatigue_model + 0.75 * fatigue_rule
        else:
            fatigue_total = alpha * fatigue_model + (1 - alpha) * fatigue_rule

        fatigue_total = max(0.0, min(100.0, fatigue_total))

        # BOOST khi mắt nhắm / gục đầu lâu
        if closed_frames >= args.closed_frames_thr:
            fatigue_total = max(fatigue_total, 85.0)
        if feat["LongestClosureSec"] > 2.0:
            fatigue_total = max(fatigue_total, 90.0)
        if feat["MaxHeadDownSec"] > 3.0:
            fatigue_total = max(fatigue_total, 95.0)

        # ----- QUÁN TÍNH CHO THANH MỨC MỆT -----
        if frame_idx == 1:
            fatigue_score_state = fatigue_total
        else:
            strong_event = (
                closed_frames >= args.closed_frames_thr or
                feat["LongestClosureSec"] > 1.0 or
                feat["MaxHeadDownSec"] > 2.0 or
                is_drowsy
            )

            if strong_event:
                # sự kiện mạnh -> nhảy mức mệt ngay (không delay)
                fatigue_score_state = fatigue_total
            else:
                # mệt nhẹ / hồi phục thì mới dùng quán tính
                alpha_up = 0.30   # tăng nhanh
                alpha_down = 0.15 # giảm nhanh hơn để THUC không treo 60–70 quá lâu
                if fatigue_total > fatigue_score_state:
                    fatigue_score_state = (
                        (1.0 - alpha_up) * fatigue_score_state + alpha_up * fatigue_total
                    )
                else:
                    fatigue_score_state = (
                        (1.0 - alpha_down) * fatigue_score_state + alpha_down * fatigue_total
                    )

        fatigue_score = fatigue_score_state

        # Nếu mất mặt lâu → ép mức mệt lên cao (ưu tiên an toàn)
        if (results is None or not getattr(results, "multi_face_landmarks", None)) and lost_frames > args.lost_thr:
            fatigue_score_state = max(fatigue_score_state, 90.0)
            fatigue_score = fatigue_score_state

        # ===== GÁN TRẠNG THÁI & BEEP =====
        model_suspect_no_phys = (
            p_drowsy_smooth > 0.7 and
            feat["PERCLOS"] < 0.2 and
            feat["LongestClosureSec"] < 1.0 and
            feat["NumYawn"] == 0 and
            not head_down_flag
        )

        if model_suspect_no_phys:
            # ÉP về bình thường, reset luôn bộ đếm buồn ngủ
            is_drowsy = False
            drowsy_frames = 0
            awake_frames = max(awake_frames, DROWSY_OFF_FRAMES)
            fatigue_score_state = min(fatigue_score_state, 40.0)
            fatigue_score = fatigue_score_state

        if results is not None and getattr(results, "multi_face_landmarks", None):
            if is_occlusion:
                status_text = "BI CHE MAT / CHE CAMERA"
                color = (0, 165, 255)
                state = STATE_ALERT
                now = time.time()
                if now - last_beep_time > BEEP_COOLDOWN and frame_idx > WARMUP_FRAMES:
                    beep()
                    last_beep_time = now
            else:
                if is_drowsy:
                    # ĐANG BUỒN NGỦ THẬT SỰ
                    if head_down_flag:
                        status_text = "BUON NGU - GUC DAU NGUY HIEM"
                    elif closed_frames >= args.closed_frames_thr:
                        status_text = "BUON NGU - CHOP MAT LAU"
                    elif yawn_frames >= YAWN_FRAMES_THR:
                        status_text = "BUON NGU - NGAP NHIU"
                    else:
                        status_text = "BUON NGU"

                    color = (0, 0, 255)
                    state = STATE_ALERT

                    now = time.time()
                    if now - last_beep_time > BEEP_COOLDOWN and frame_idx > WARMUP_FRAMES:
                        beep()
                        last_beep_time = now
                else:
                    if yawn_frames >= YAWN_FRAMES_THR:
                        status_text = "NGAP NHIU - CO DAU HIEU MET"
                        color = (0, 215, 255)
                        state = STATE_WARNING
                    else:
                        status_text = "THUC"
                        color = (0, 255, 0)

                        if model_suspect_no_phys:
                            state = STATE_NORMAL
                        else:
                            if fatigue_score > 85:
                                state = STATE_ALERT
                            elif fatigue_score > 55:
                                state = STATE_WARNING
                            else:
                                state = STATE_NORMAL

            # vẽ lại bbox với màu cuối cùng
            if 'x_min' in locals():
                cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), color, 2)

        # ===== VẼ UI LÊN FRAME =====
        frame = draw_ui(
            frame,
            state=state,
            fatigue_score=fatigue_score,
            status_text=status_text,
            p_drowsy_smooth=p_drowsy_smooth,
            ear=ear_val if args.show_ear else None,
            mar=mar_val if args.show_ear else None,
            driver_name="Tai xe A",
            debug=args.show_ear,
        )

        cv2.imshow("He thong giam sat buon ngu tai xe - CNN+LSTM + Rule-based", frame)

        # FIX FPS: giữ ~TARGET_FPS
        elapsed = time.time() - t0
        frame_duration = 1.0 / TARGET_FPS
        if elapsed < frame_duration:
            time.sleep(frame_duration - elapsed)

        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # ESC
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
