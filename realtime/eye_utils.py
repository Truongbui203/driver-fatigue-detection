# eye_utils.py
import numpy as np
from collections import deque

# Landmarks dùng cho FaceMesh
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]
MOUTH = [13, 14, 78, 308]


# ===== EAR / MAR =====
def dist(a, b):
    return np.linalg.norm(a - b)


def calc_EAR(pts):
    """
    pts: np.array shape (6,2)
    """
    A = dist(pts[1], pts[5])
    B = dist(pts[2], pts[4])
    C = dist(pts[0], pts[3]) + 1e-6
    return (A + B) / (2.0 * C)


def calc_MAR(pts):
    """
    pts: np.array shape (4,2) [top, bottom, left, right]
    """
    return dist(pts[0], pts[1]) / (dist(pts[2], pts[3]) + 1e-6)


# ===== TÍNH FEATURE RULE-BASED TỪ CỬA SỔ BOOL =====
def compute_fatigue_features(
    closed_hist: deque,
    yawn_hist: deque,
    head_down_hist: deque,
    fps_est: float = 30.0,
):
    """
    closed_hist, yawn_hist, head_down_hist: deque[bool]
    """
    closed_arr = np.array(list(closed_hist), dtype=bool)
    yawn_arr = np.array(list(yawn_hist), dtype=bool)
    head_arr = np.array(list(head_down_hist), dtype=bool)

    T = len(closed_arr)
    if T == 0:
        return {
            "PERCLOS": 0.0,
            "LongestClosureSec": 0.0,
            "BlinkFreqPerMin": 0.0,
            "MAR_Yawn_Ratio": 0.0,
            "NumYawn": 0,
            "HeadDownRatio": 0.0,
            "MaxHeadDownSec": 0.0,
        }

    # ----- EAR based -----
    perclos = closed_arr.sum() / T

    longest_close_frames = 0
    blink_count = 0
    current = 0
    for i in range(T):
        if closed_arr[i]:
            current += 1
        else:
            if current > 0:
                if 2 <= current <= 8:
                    blink_count += 1
                longest_close_frames = max(longest_close_frames, current)
                current = 0
    if current > 0:
        if 2 <= current <= 8:
            blink_count += 1
        longest_close_frames = max(longest_close_frames, current)

    longest_close_sec = longest_close_frames / fps_est
    duration_sec = T / fps_est if fps_est > 0 else 0.0
    blink_freq_per_min = (
        blink_count / duration_sec * 60.0 if duration_sec > 0 else 0.0
    )

    # ----- MAR based -----
    mar_yawn_ratio = yawn_arr.sum() / T

    yawn_count = 0
    current = 0
    min_yawn_frames = int(0.5 * fps_est)  # ngáp >= 0.5s
    for i in range(T):
        if yawn_arr[i]:
            current += 1
        else:
            if current >= min_yawn_frames:
                yawn_count += 1
            current = 0
    if current >= min_yawn_frames:
        yawn_count += 1

    # ----- Head-down -----
    head_down_ratio = head_arr.sum() / T

    head_current = 0
    max_head_down_frames = 0
    for i in range(T):
        if head_arr[i]:
            head_current += 1
        else:
            max_head_down_frames = max(max_head_down_frames, head_current)
            head_current = 0
    max_head_down_frames = max(max_head_down_frames, head_current)
    max_head_down_sec = max_head_down_frames / fps_est

    return {
        "PERCLOS": float(perclos),
        "LongestClosureSec": float(longest_close_sec),
        "BlinkFreqPerMin": float(blink_freq_per_min),
        "MAR_Yawn_Ratio": float(mar_yawn_ratio),
        "NumYawn": int(yawn_count),
        "HeadDownRatio": float(head_down_ratio),
        "MaxHeadDownSec": float(max_head_down_sec),
    }


def compute_rule_score(feat: dict) -> float:
    """
    Biến feature thành fatigue_rule (0–100).
    """
    P = feat["PERCLOS"]
    L = feat["LongestClosureSec"]
    Y = feat["NumYawn"]
    H = feat["HeadDownRatio"]

    fatigue_rule = 0.0

    # Mắt nhắm nhiều
    fatigue_rule += min(60.0, P * 100.0)

    # Nhắm mắt lâu
    if L > 1.0:
        fatigue_rule += 10.0
    if L > 2.0:
        fatigue_rule += 20.0

    # Ngáp
    fatigue_rule += min(20.0, Y * 5.0)

    # Cúi đầu
    fatigue_rule += min(20.0, H * 100.0) * 0.5

    fatigue_rule = max(0.0, min(100.0, fatigue_rule))
    return fatigue_rule
