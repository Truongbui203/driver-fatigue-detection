
import cv2
import time
import argparse
from collections import deque

import numpy as np
import torch
import torch.nn.functional as F
import mediapipe as mp
import sys
import math

log_f = open("fatigue_log.csv", "w")
log_f.write("frame,fatigue_score,p_drowsy\n")

sys.path.append(r"D:\BCTN\DMS_DriverFatigue\src")
from model_cnn_lstm import CNNLSTMStreaming

# Module tach rieng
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

SEQ_LEN_STREAM = 16


FEATURE_WIN_FRAMES = 300  

WARMUP_FRAMES = 30          
DROWSY_ON_FRAMES = 7        
DROWSY_OFF_FRAMES = 15      
HEAD_DOWN_FRAMES_THR = 15   
HEAD_DOWN_Y_OFFSET_RATIO = 0.12  


OCCLUSION_EAR_THR = 0.08
OCCLUSION_FRAMES_THR = 12


YAWN_FRAMES_THR = 10  

BLINK_MAX_SEC = 0.8       
LONG_CLOSE_SEC = 1.2      
NOD_MIN_SEC = 0.5         


TARGET_FPS = 25          
FACE_DETECT_STEP = 1     

PROB_FRAMES_THR = 4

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


# ===== Tien xu ly anh cho CNN =====
def preprocess_face(face_img, img_size=128, device="cpu"):
    face_img = cv2.resize(face_img, (img_size, img_size))
    face_img = cv2.GaussianBlur(face_img, (3, 3), 0)
    face_img = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
    face_img = face_img.astype(np.float32) / 255.0
    face_img = np.transpose(face_img, (2, 0, 1))
    tensor = torch.from_numpy(face_img).unsqueeze(0).to(device)  # (1,3,H,W)
    return tensor


def safe_get_p_drowsy(model, frame_seq, device):
    """
    Ham goi forward + softmax cho CNN+LSTM
    de chong loi shape / dang output la.
    """
    if len(frame_seq) < SEQ_LEN_STREAM:
        return 0.0

    # (T,3,H,W) -> (1,T,3,H,W)
    x_seq = torch.stack(list(frame_seq), dim=0)   
    x_seq = x_seq.unsqueeze(0).to(device)         

    with torch.no_grad():
        out = model(x_seq)

        
        if isinstance(out, (tuple, list)):
            logits = out[0]
        else:
            logits = out

        # Ep logits ve tensor
        if not torch.is_tensor(logits):
            logits = torch.as_tensor(logits, device=device)

        # Cac dang co the xay ra:
        # (B,T,C), (T,C), (B,C), (C,), ...
        if logits.dim() == 3:
            # (B,T,C) -> lay frame cuoi T
            logits = logits[:, -1, :]  # (B,C)
        elif logits.dim() == 2:
            pass
        elif logits.dim() == 1:
            logits = logits.unsqueeze(0)  # (1,C)
        else:
            logits = logits.reshape(-1, logits.shape[-1])

        # Dam bao la (1,C)
        if logits.size(0) > 1:
            logits = logits[0:1, :]

        probs = F.softmax(logits, dim=-1)  # (1,C)

        C = probs.size(1)
        if C >= 2:
            # Gia dinh class 1 la Drowsy
            p_drowsy = float(probs[0, 1].item())
        else:
            # Truong hop chi co 1 logit -> coi la prob drowsy
            p_drowsy = float(probs[0, 0].item())

        p_drowsy = max(0.0, min(1.0, p_drowsy))
        return p_drowsy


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
        default=20,   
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

    print(f"[INFO] Loading model from: {args.model_path}")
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

    # Chuoi frame cho LSTM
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

    # Giam do phan giai de MediaPipe nhe hon
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    fps_est = cap.get(cv2.CAP_PROP_FPS)
    if (fps_est is None) or (fps_est <= 1) or math.isnan(fps_est):
        fps_est = 30.0

    # Histories
    prob_hist = deque(maxlen=args.win_size)
    ear_hist = deque(maxlen=25)
    mar_hist = deque(maxlen=15)
    bbox_hist = deque(maxlen=5)

    
    tracker = None
    tracker_ok = False
    last_bbox = None  

    USE_TRACKER_BACKUP = True
    TRACKER_MAX_LOST = 120     
    TRACKER_REINIT_EVERY = 5  

   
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

    
    fatigue_score_state = 0.0
   
    fatigue_display = 0.0

    face_not_found_count = 0
    last_results = None

    nod_state = 0            
    nod_down_start_t = 0.0
    last_nod_time = 0.0
    nod_count = 0

    NOD_DOWN_OFFSET_RATIO = 0.14   
    NOD_UP_OFFSET_RATIO   = 0.06  
    NOD_MAX_SEC = 1.5              
    NOD_COOLDOWN_SEC = 1.0         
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

        
        if frame_idx % FACE_DETECT_STEP == 0:
            results = face_mesh.process(rgb)
            last_results = results
        else:
            results = last_results

        status_text = "KHONG PHAT HIEN TAI XE"
        p_drowsy_smooth = 0.0
        ear_val = 0.0
        mar_val = 0.0
        state = STATE_NORMAL
        fatigue_score = float(fatigue_display)  

        # flags cho feature window
        eye_closed_flag = False
        yawn_flag = False
        head_down_flag = False

        # flags su kien UI
        blink_flag = False          
        long_close_flag = False     
        nod_flag = False            
        yawn_event_flag = False     
        cond_yawn = False           
        lim_dim_flag = False        


        head_down_by_tracker = False

        if results is not None and getattr(results, "multi_face_landmarks", None):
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
                    ear_open_baseline = (1.0 - alpha_b) * ear_open_baseline + alpha_b * ear_val

            # EAR threshold dong
            if ear_open_baseline is not None:
                ear_thr_dynamic = max(args.ear_thr, ear_open_baseline * args.ear_closed_ratio)
            else:
                ear_thr_dynamic = args.ear_thr

            # GLASSES MODE
            glasses_mode = False
            if ear_open_baseline is not None and ear_open_baseline < 0.17:
                glasses_mode = True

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

        
            if USE_TRACKER_BACKUP:
                bx = int(x_min)
                by = int(y_min)
                bw = int(max(10, x_max - x_min))
                bh = int(max(10, y_max - y_min))
                last_bbox = (bx, by, bw, bh)

                if tracker is None:
                    try:
                        tracker = cv2.TrackerCSRT_create()
                    except Exception:
                        tracker = cv2.TrackerKCF_create()
                    tracker.init(frame, last_bbox)
                    tracker_ok = True
                else:
                  
                    if not tracker_ok:
                        try:
                            tracker = cv2.TrackerCSRT_create()
                        except Exception:
                            tracker = cv2.TrackerKCF_create()
                        tracker.init(frame, last_bbox)
                        tracker_ok = True

           
            y_center = (y_min + y_max) / 2.0
            if baseline_head_y is None:
                baseline_head_y = y_center
            else:

                y_diff_tmp = y_center - baseline_head_y

                if y_diff_tmp < 0.06 * h:   
                    alpha_h = 0.02
                    baseline_head_y = (1.0 - alpha_h) * baseline_head_y + alpha_h * y_center

            head_down = False
            if baseline_head_y is not None:
                if y_center - baseline_head_y > HEAD_DOWN_Y_OFFSET_RATIO * h:
                    head_down_frames += 1
                else:
                    head_down_frames = max(0, head_down_frames - 1)

                if head_down_frames >= HEAD_DOWN_FRAMES_THR:
                    head_down_by_tracker = True


            head_down_flag = head_down

            # ===== NOD DETECTION (GAT GU) - DOWN->UP cycle =====
            now = time.time()
            nod_flag = False
            if baseline_head_y is not None:
                y_diff = y_center - baseline_head_y  
                down_thr = NOD_DOWN_OFFSET_RATIO * h
                up_thr = NOD_UP_OFFSET_RATIO * h
                

                if nod_state == 0:
                    if (y_diff > down_thr) and ((now - last_nod_time) > NOD_COOLDOWN_SEC):
                        nod_state = 1
                        nod_down_start_t = now

                elif nod_state == 1:
                    dur = now - nod_down_start_t

                    if y_diff < up_thr:
                        if NOD_MIN_SEC <= dur <= NOD_MAX_SEC:
                            nod_flag = True
                            nod_count += 1
                            last_nod_time = now
                        nod_state = 0

            
                    elif dur > NOD_MAX_SEC:
                        nod_state = 0

            
            face_crop = frame[y_min:y_max, x_min:x_max]
            if face_crop.size == 0:
                face_crop = frame

            
            inp = preprocess_face(face_crop, img_size=128, device=device)
            frame_seq.append(inp.squeeze(0).cpu())

            p_drowsy = safe_get_p_drowsy(model, frame_seq, device)
            prob_hist.append(p_drowsy)

            if len(prob_hist) > 0:
                p_mean = float(np.mean(prob_hist))
                p_median = float(np.median(prob_hist))
                
                p_drowsy_smooth = 0.3 * p_mean + 0.7 * p_median
            else:
                p_drowsy_smooth = 0.0

            
            frames_high_prob = sum(1 for v in prob_hist if v > args.thr_prob)

            
            if ear_val < ear_thr_dynamic:
                closed_frames += 1
                eye_closed_flag = True
            else:
                closed_frames = max(0, closed_frames - 1)
                eye_closed_flag = False

        
            cond_yawn = mar_val > args.mar_thr
            if cond_yawn:
                yawn_frames += 1
                yawn_flag = True
            else:
                yawn_frames = max(0, yawn_frames - 1)
                yawn_flag = False

            is_yawn_strong = yawn_frames >= YAWN_FRAMES_THR

            yawn_event_flag = bool(cond_yawn or yawn_frames > 0)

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

            cond_model = (
                p_drowsy_smooth > args.thr_prob
                and frames_high_prob >= min(PROB_FRAMES_THR, len(prob_hist))
            )
            cond_eyes = closed_frames >= args.closed_frames_thr
            cond_head_down = head_down
            cond_yawn_strong = is_yawn_strong

            if not is_occlusion:
                if glasses_mode:
                    hard_drowsy = cond_head_down
                    soft_drowsy = cond_model and cond_yawn_strong
                else:
                    hard_drowsy = (
                        (cond_eyes and cond_model)
                        or (cond_head_down and (cond_model or cond_eyes))
                    )
                    soft_drowsy = cond_model and (cond_eyes or cond_yawn_strong)
            else:
                hard_drowsy = False
                soft_drowsy = False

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
                if (not is_drowsy) and (drowsy_frames >= DROWSY_ON_FRAMES):
                    is_drowsy = True
                if is_drowsy and (awake_frames >= DROWSY_OFF_FRAMES):
                    is_drowsy = False

            color = (0, 255, 0)
            cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), color, 2)
        else:

            lost_frames += 1
            face_not_found_count += 1


            closed_frames = 0
            occlusion_frames = 0
            is_occlusion = False
            yawn_frames = 0
            eye_closed_flag = False
            yawn_flag = False
            blink_flag = False
            long_close_flag = False
            yawn_event_flag = False

            head_down_frames = max(0, head_down_frames - 1)

            head_down_by_tracker = False
            deep_head_down = False

            if USE_TRACKER_BACKUP and (tracker is not None) and (last_bbox is not None) and (lost_frames <= TRACKER_MAX_LOST):

                if (lost_frames % TRACKER_REINIT_EVERY) == 0 and tracker_ok:
                    try:
                        tracker = cv2.TrackerCSRT_create()
                    except Exception:
                        tracker = cv2.TrackerKCF_create()
                    tracker.init(frame, last_bbox)
                    tracker_ok = True

                ok, box = tracker.update(frame)
                tracker_ok = bool(ok)

                if tracker_ok:
                    tx, ty, tw, th = [int(v) for v in box]


                    tx = max(0, min(w - 2, tx))
                    ty = max(0, min(h - 2, ty))
                    tw = max(10, min(w - tx - 1, tw))
                    th = max(10, min(h - ty - 1, th))
                    last_bbox = (tx, ty, tw, th)

                    cv2.rectangle(frame, (tx, ty), (tx + tw, ty + th), (0, 215, 255), 2)

                    if baseline_head_y is not None:
                        y_center_trk = ty + th / 2.0
                        y_diff = y_center_trk - baseline_head_y  

                    
                        deep_head_down = (y_diff > (0.22 * h))

                        if y_diff > (HEAD_DOWN_Y_OFFSET_RATIO * h):
                            head_down_frames += 2
                        else:
                            head_down_frames = max(0, head_down_frames - 1)

                        if (head_down_frames >= HEAD_DOWN_FRAMES_THR) or deep_head_down:
                            head_down_by_tracker = True
                    else:
                        deep_head_down = False
            
            if head_down_by_tracker:
                head_down_flag = True

              
                status_text = "GUC DAU NGUY HIEM"
                state = STATE_ALERT
                color = (0, 0, 255)

                now = time.time()
                if now - last_beep_time > BEEP_COOLDOWN and frame_idx > WARMUP_FRAMES:
                    beep()
                    last_beep_time = now

            else:
                head_down_flag = False

                if lost_frames > args.lost_thr:
                    status_text = "KHONG PHAT HIEN MAT"
                    color = (0, 165, 255)
                    state = STATE_ALERT

                    now = time.time()
                    if now - last_beep_time > BEEP_COOLDOWN and frame_idx > WARMUP_FRAMES:
                        beep()
                        last_beep_time = now
                else:
                
                    status_text = "KHONG PHAT HIEN MAT"
                    color = (255, 255, 0)
                    state = STATE_WARNING


            if face_not_found_count > 10 and (not head_down_by_tracker):
                drowsy_frames = 0
                awake_frames = 0
                is_drowsy = False
                frame_seq.clear()
                prob_hist.clear()

        closed_flag_hist.append(bool(eye_closed_flag))
        yawn_flag_hist.append(bool(yawn_flag))
        head_down_flag_hist.append(bool(head_down_flag))

        feat = compute_fatigue_features(
            closed_flag_hist,
            yawn_flag_hist,
            head_down_flag_hist,
            fps_est=fps_est,
        )
        fatigue_rule = compute_rule_score(feat)
        fatigue_model = p_drowsy_smooth * 100.0

        if results is not None and getattr(results, "multi_face_landmarks", None) and not is_occlusion:
            if "glasses_mode" in locals() and glasses_mode:
                alpha = 0.3  
            else:
                alpha = 0.4  
        else:
            alpha = 0.4

        light_or_no_fatigue = (
            feat["PERCLOS"] < 0.20
            and feat["LongestClosureSec"] < 1.0
            and feat["HeadDownRatio"] < 0.25
            and feat["NumYawn"] <= 1
        )

        if light_or_no_fatigue:
            
            fatigue_total = min(alpha * fatigue_model + (1 - alpha) * fatigue_rule, 30.0)
        else:
            fatigue_total = alpha * fatigue_model + (1 - alpha) * fatigue_rule

        fatigue_total = max(0.0, min(100.0, fatigue_total))

       
        if closed_frames >= args.closed_frames_thr:
            fatigue_total = max(fatigue_total, 75.0)
        if feat["LongestClosureSec"] > 1.8:
            fatigue_total = max(fatigue_total, 80.0)
        if feat["MaxHeadDownSec"] > 2.5:
            fatigue_total = max(fatigue_total, 85.0)

       
        if nod_flag:
            fatigue_total = max(fatigue_total, 70.0)

       
        if frame_idx == 1:
            fatigue_score_state = fatigue_total
        else:
            if fps_est > 0:
                closed_secs_strong = closed_frames / fps_est
            else:
                closed_secs_strong = 0.0

            strong_event = (
                closed_secs_strong >= 1.0
                or feat["LongestClosureSec"] > 1.3
                or feat["MaxHeadDownSec"] > 2.5
                or is_drowsy
                or nod_flag
            )

            if strong_event:
                alpha_up_core = 0.45
                alpha_down_core = 0.25
            else:
                alpha_up_core = 0.30
                alpha_down_core = 0.25

            if fatigue_total > fatigue_score_state:
                new_state = (1.0 - alpha_up_core) * fatigue_score_state + alpha_up_core * fatigue_total
            else:
                new_state = (1.0 - alpha_down_core) * fatigue_score_state + alpha_down_core * fatigue_total

         
            max_up_step = 10.0
            max_down_step = 8.0
            delta_core = new_state - fatigue_score_state
            if delta_core > max_up_step:
                new_state = fatigue_score_state + max_up_step
            elif delta_core < -max_down_step:
                new_state = fatigue_score_state - max_down_step

            fatigue_score_state = new_state

        fatigue_score_state = max(0.0, min(100.0, fatigue_score_state))

 
        if (results is None or not getattr(results, "multi_face_landmarks", None)) and lost_frames > args.lost_thr:
            fatigue_score_state = max(fatigue_score_state, 80.0)


        if frame_idx == 1:
            fatigue_display = fatigue_score_state
        else:
            if fatigue_score_state > fatigue_display:
                beta_up = 0.30
                target_disp = fatigue_score_state
                new_disp = (1.0 - beta_up) * fatigue_display + beta_up * target_disp
            else:
                beta_down = 0.20
                target_disp = fatigue_score_state
                new_disp = (1.0 - beta_down) * fatigue_display + beta_down * target_disp


            max_up_disp = 8.0
            max_down_disp = 6.0
            delta_disp = new_disp - fatigue_display
            if delta_disp > max_up_disp:
                new_disp = fatigue_display + max_up_disp
            elif delta_disp < -max_down_disp:
                new_disp = fatigue_display - max_down_disp

            fatigue_display = new_disp

        fatigue_display = max(0.0, min(100.0, fatigue_display))
        fatigue_score = fatigue_display  

        if fps_est > 0:
            closed_secs = closed_frames / fps_est
        else:
            closed_secs = 0.0

        long_close_flag = (closed_secs >= LONG_CLOSE_SEC)

     
        if eye_closed_flag and 0.05 < closed_secs < BLINK_MAX_SEC:
            blink_flag = True


        lim_dim_flag = False
        if (
            (not long_close_flag)
            and (not nod_flag)
            and feat["PERCLOS"] >= 0.25
            and feat["PERCLOS"] < 0.55
            and feat["LongestClosureSec"] < LONG_CLOSE_SEC
            and (not head_down_flag)
        ):
            lim_dim_flag = True


        model_suspect_no_phys = (
            p_drowsy_smooth > 0.7
            and feat["PERCLOS"] < 0.2
            and feat["LongestClosureSec"] < 1.0
            and feat["NumYawn"] == 0
            and not head_down_flag
        )

        if model_suspect_no_phys and ('frames_high_prob' in locals()) and (frames_high_prob < max(PROB_FRAMES_THR + 2, 8)):

            is_drowsy = False
            drowsy_frames = 0
            awake_frames = max(awake_frames, DROWSY_OFF_FRAMES)

            fatigue_score_state = min(fatigue_score_state, 30.0)
            fatigue_display = min(fatigue_display, 30.0)
            fatigue_score = fatigue_display

            frame_seq.clear()
            prob_hist.clear()


        forced_level = None


        if feat["MaxHeadDownSec"] >= 2.5:
            forced_level = 4  
        elif long_close_flag or feat["LongestClosureSec"] >= LONG_CLOSE_SEC:
            forced_level = 3  
        elif nod_flag or feat["MaxHeadDownSec"] >= 1.5:
            forced_level = 3  

        if lim_dim_flag and forced_level is None:
            forced_level = 2


        if forced_level == 2 and fatigue_score < 40.0:
            fatigue_score = 40.0
        elif forced_level == 3 and fatigue_score < 60.0:
            fatigue_score = 60.0
        elif forced_level == 4 and fatigue_score < 80.0:
            fatigue_score = 80.0


        if fatigue_score < 40:
            fatigue_level_text = "MUC 1: TINH TAO"
            base_state = STATE_NORMAL
        elif fatigue_score < 60:
            fatigue_level_text = "MUC 2: HOI MET"
            base_state = STATE_WARNING
        elif fatigue_score < 80:
            fatigue_level_text = "MUC 3: NEN DUNG XE NGHI"
            base_state = STATE_WARNING
        else:
            fatigue_level_text = "MUC 4: NGUY HIEM - CAN DUNG XE NGAY"
            base_state = STATE_ALERT

   
        if results is not None and getattr(results, "multi_face_landmarks", None):
            if is_occlusion:
                status_text = "KHONG PHAT HIEN MAT TAI XE"
                color = (0, 165, 255)
                state = STATE_ALERT
                now = time.time()
                if now - last_beep_time > BEEP_COOLDOWN and frame_idx > WARMUP_FRAMES:
                    beep()
                    last_beep_time = now
            else:
           
                status_text = fatigue_level_text
                state = base_state


                if feat["MaxHeadDownSec"] >= 2.5:
                    status_text = "GUC DAU NGUY HIEM "
                elif long_close_flag or feat["LongestClosureSec"] >= LONG_CLOSE_SEC:
                    status_text = "NHAM MAT LAU "
                elif nod_flag or feat["MaxHeadDownSec"] >= 1.5:
                    status_text = "GAT GU "
                elif lim_dim_flag:
                    status_text = "MAT LIM DIM "
                elif yawn_event_flag:
                    if yawn_frames >= YAWN_FRAMES_THR:
                        status_text = "NGAP NHIEU "
                    else:
                        status_text = "NGAP - " + fatigue_level_text
                elif blink_flag and base_state == STATE_NORMAL:
                    status_text = "CHOP MAT  " + fatigue_level_text
                elif model_suspect_no_phys:
                    status_text = fatigue_level_text

                if state == STATE_ALERT:
                    color = (0, 0, 255)
                elif state == STATE_WARNING:
                    color = (0, 215, 255)
                else:
                    color = (0, 255, 0)

                risky_behaviour = (
                    long_close_flag
                    or nod_flag
                    or feat["PERCLOS"] > 0.4
                    or feat["MaxHeadDownSec"] > 2.0
                )
                if fatigue_score >= 80.0 and risky_behaviour and frame_idx > WARMUP_FRAMES:
                    now = time.time()
                    if now - last_beep_time > BEEP_COOLDOWN:
                        beep()
                        last_beep_time = now

            if "x_min" in locals():
                cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), color, 2)


            log_f.write(f"{frame_idx},{fatigue_score:.2f},{p_drowsy_smooth:.3f}\n")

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

        cv2.imshow("He thong giam sat muc met tai xe - CNN+LSTM + Rule-based", frame)


        elapsed = time.time() - t0
        frame_duration = 1.0 / TARGET_FPS
        if elapsed < frame_duration:
            time.sleep(frame_duration - elapsed)

        key = cv2.waitKey(1) & 0xFF
        if key == 27:  
            break

    cap.release()
    cv2.destroyAllWindows()
    log_f.close()


if __name__ == "__main__":
    main()
