import csv
import matplotlib.pyplot as plt

frames = []
fatigue_scores = []
p_drowsy_vals = []

with open("fatigue_log.csv", newline="", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    for row in reader:
        try:
            frames.append(int(row["frame"]))
            fatigue_scores.append(float(row["fatigue_score"]))
            p_drowsy_vals.append(float(row["p_drowsy"]))
        except ValueError:
            # bỏ qua dòng lỗi (nếu có)
            continue

# Biểu đồ 1: Fatigue Score theo thời gian
plt.figure()
plt.plot(frames, fatigue_scores)
plt.xlabel("Frame")
plt.ylabel("Fatigue Score")
plt.title("Fatigue Score theo thời gian")
plt.tight_layout()
plt.show()

# Biểu đồ 2: p_drowsy theo thời gian (nếu bạn muốn)
plt.figure()
plt.plot(frames, p_drowsy_vals)
plt.xlabel("Frame")
plt.ylabel("p_drowsy")
plt.title("Xác suất buồn ngủ theo thời gian")
plt.tight_layout()
plt.show()
