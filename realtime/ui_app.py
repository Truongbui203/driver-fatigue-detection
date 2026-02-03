# ui_app.py
import cv2
import datetime

# ===== UI: trạng thái + mức mệt =====
# Dùng enum số cho state, dễ so sánh & mở rộng
STATE_NORMAL = 0
STATE_WARNING = 1
STATE_ALERT = 2

# Text hiển thị (không dấu để tránh lỗi font OpenCV)
STATE_LABEL = {
    STATE_NORMAL: "BINH THUONG",
    STATE_WARNING: "CANH BAO",
    STATE_ALERT: "NGUY HIEM",
}

COLOR_BG_BAR = (30, 30, 30)
COLOR_NORMAL = (60, 200, 60)
COLOR_WARNING = (0, 215, 255)
COLOR_ALERT = (0, 0, 255)
COLOR_TEXT = (255, 255, 255)

STATE_COLOR = {
    STATE_NORMAL: COLOR_NORMAL,
    STATE_WARNING: COLOR_WARNING,
    STATE_ALERT: COLOR_ALERT,
}


def draw_ui(
    frame,
    state,
    fatigue_score,
    status_text="",
    p_drowsy_smooth=None,
    ear=None,
    mar=None,
    driver_name="Tai xe",
    debug=False,
):
    h, w, _ = frame.shape

    # --------- 1) THANH TRÊN ----------
    bar_h = 40
    cv2.rectangle(frame, (0, 0), (w, bar_h), COLOR_BG_BAR, -1)

    # "pill" trạng thái bên trái
    pill_x1, pill_y1 = 10, 5
    pill_x2, pill_y2 = 260, bar_h - 5
    state_color = STATE_COLOR.get(state, COLOR_NORMAL)
    cv2.rectangle(frame, (pill_x1, pill_y1), (pill_x2, pill_y2), state_color, -1)

    # Lấy text trạng thái từ mapping
    state_label = STATE_LABEL.get(state, "KHONG RO")
    text_state = f"TRANG THAI: {state_label}"
    cv2.putText(
        frame,
        text_state,
        (pill_x1 + 10, pill_y2 - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        COLOR_TEXT,
        2,
        cv2.LINE_AA,
    )

    # Thời gian + tên tài xế bên phải
    now_str = datetime.datetime.now().strftime("%H:%M:%S")
    cv2.putText(
        frame,
        f"Thoi gian: {now_str}",
        (w - 260, 15),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (200, 200, 200),
        1,
        cv2.LINE_AA,
    )

    cv2.putText(
        frame,
        f"Ho so: {driver_name}",
        (w - 260, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (200, 200, 200),
        1,
        cv2.LINE_AA,
    )

    # --------- 2) THANH MỨC MỆT ----------
    meter_h = 30
    meter_y1 = h - meter_h - 10
    meter_y2 = h - 10
    meter_x1 = 10
    meter_x2 = w - 10

    cv2.rectangle(frame, (meter_x1, meter_y1), (meter_x2, meter_y2), (40, 40, 40), -1)

    score = max(0, min(100, int(fatigue_score)))
    total_w = meter_x2 - meter_x1
    fill_w = int(total_w * score / 100.0)

    # Màu meter bám theo ngưỡng mức mệt:
    # <40  -> NORMAL (MUC 1)
    # 40–80 -> WARNING (MUC 2–3)
    # >=80 -> ALERT (MUC 4)
    if score < 40:
        meter_color = COLOR_NORMAL
    elif score < 80:
        meter_color = COLOR_WARNING
    else:
        meter_color = COLOR_ALERT

    cv2.rectangle(
        frame,
        (meter_x1, meter_y1),
        (meter_x1 + fill_w, meter_y2),
        meter_color,
        -1,
    )

    cv2.rectangle(
        frame,
        (meter_x1, meter_y1),
        (meter_x2, meter_y2),
        (80, 80, 80),
        2,
    )

    cv2.putText(
        frame,
        f"Muc met: {score} / 100",
        (meter_x1 + 10, meter_y2 - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        COLOR_TEXT,
        2,
        cv2.LINE_AA,
    )

    # --------- 3) STATUS + p_drowsy ----------
    y_line = bar_h + 25
    if status_text:
        cv2.putText(
            frame,
            f"Trang thai chi tiet: {status_text}",
            (10, y_line),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        y_line += 25

    #if p_drowsy_smooth is not None:
    #    cv2.putText(
     #       frame,
      #      f"Xac suat buon ngu (model): {p_drowsy_smooth:.2f}",
       #     (10, y_line),
        #    cv2.FONT_HERSHEY_SIMPLEX,
         #   0.6,
          #  (220, 220, 220),
           # 2,
            #cv2.LINE_AA,
        #)
    #    y_line += 25

    # --------- 4) DEBUG EAR/MAR ----------
    if debug:
        debug_x1, debug_y1 = 10, y_line + 10
        debug_x2, debug_y2 = 260, debug_y1 + 90

        overlay = frame.copy()
        cv2.rectangle(
            overlay,
            (debug_x1, debug_y1),
            (debug_x2, debug_y2),
            (0, 0, 0),
            -1,
        )
        alpha = 0.4
        frame[:] = cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)

        yy = debug_y1 + 20
        cv2.putText(
            frame,
            "DEBUG:",
            (debug_x1 + 10, yy),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (220, 220, 220),
            1,
            cv2.LINE_AA,
        )
        yy += 20

        if ear is not None:
            cv2.putText(
                frame,
                f"EAR: {ear:.3f}",
                (debug_x1 + 10, yy),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (220, 220, 220),
                1,
                cv2.LINE_AA,
            )
            yy += 20

        if mar is not None:
            cv2.putText(
                frame,
                f"MAR: {mar:.3f}",
                (debug_x1 + 10, yy),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (220, 220, 220),
                1,
                cv2.LINE_AA,
            )
            yy += 20

    # --------- 5) VIỀN ĐỎ KHI ALERT ----------
    if state == STATE_ALERT:
        thickness = 4
        cv2.rectangle(frame, (0, 0), (w - 1, h - 1), COLOR_ALERT, thickness)

    return frame
