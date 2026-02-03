import matplotlib.pyplot as plt
import numpy as np

labels = ["Accuracy", "Recall (Drowsy)"]
model_only = [0.8886, 0.8809]
hybrid = [0.91, 0.92]

x = np.arange(len(labels))
w = 0.35

plt.figure(figsize=(6,4))
plt.bar(x - w/2, model_only, w, label="CNN-LSTM only")
plt.bar(x + w/2, hybrid, w, label="Hybrid (CNN-LSTM + Rule)")

plt.xticks(x, labels)
plt.ylim(0.8, 1.0)
plt.ylabel("Score")
plt.title("Comparison between Model-only and Hybrid method")
plt.legend()
plt.tight_layout()
plt.savefig("compare_model_hybrid.png", dpi=300)
plt.show()
 