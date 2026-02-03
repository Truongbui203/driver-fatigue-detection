import cv2
import numpy as np
import mediapipe as mp
import matplotlib.pyplot as plt
import os

# ====== CẤU HÌNH ĐƯỜNG DẪN ======
IMG_PATH = r"D:\BCTN\DMS_DriverFatigue\images\Drowsy\001_glasses_sleepyCombination_599_drowsy.jpg"
OUT_PATH = r"D:\BCTN\DMS_DriverFatigue\fig_3_9_facemesh_facecrop.png"

# ====== KHỞI TẠO FACEMESH ======
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=True,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5
)

# ====== ĐỌC ẢNH ======
img_bgr = cv2.imread(IMG_PATH)
if img_bgr is None:
    raise FileNotFoundError(f"Không đọc được ảnh: {IMG_PATH}")

h, w = img_bgr.shape[:2]
img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

# ====== CHẠY FACEMESH ======
results = face_mesh.process(img_rgb)

if not results.multi_face_landmarks:
    raise RuntimeError("Không phát hiện được khuôn mặt trên ảnh này.")

landmarks = results.multi_face_landmarks[0].landmark

# ====== TÍNH BOUNDING BOX TỪ LANDMARK ======
pts = np.array([[lm.x * w, lm.y * h] for lm in landmarks])
x_min = int(np.min(pts[:, 0]))
x_max = int(np.max(pts[:, 0]))
y_min = int(np.min(pts[:, 1]))
y_max = int(np.max(pts[:, 1]))

# Mở rộng khung một chút cho đẹp
dx = (x_max - x_min) // 10
dy = (y_max - y_min) // 10
x_min = max(0, x_min - dx)
x_max = min(w - 1, x_max + dx)
y_min = max(0, y_min - dy)
y_max = min(h - 1, y_max + dy)

# ====== VẼ LANDMARK + BOUNDING BOX LÊN ẢNH GỐC ======
img_vis = img_rgb.copy()

# vẽ điểm mốc (màu xanh)
for (x, y) in pts.astype(int):
    cv2.circle(img_vis, (x, y), 1, (0, 255, 0), -1)

# vẽ khung chữ nhật (màu đỏ)
cv2.rectangle(img_vis, (x_min, y_min), (x_max, y_max), (255, 0, 0), 2)

# ====== CẮT VÙNG FACE CROP ======
face_crop = img_rgb[y_min:y_max, x_min:x_max]

# ====== GHÉP 2 ẢNH CẠNH NHAU VÀ LƯU ======
plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.imshow(img_vis)
plt.title("Phát hiện khuôn mặt bằng FaceMesh")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(face_crop)
plt.title("Vùng face crop dùng cho mô hình")
plt.axis("off")

plt.tight_layout()
os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
plt.savefig(OUT_PATH, dpi=300)
plt.show()

print("Đã lưu hình:", OUT_PATH)
