import matplotlib.pyplot as plt

metrics = ["Accuracy", "Precision", "Recall", "F1-score"]
values  = [0.8235, 1.00, 0.70, 0.82]

plt.figure(figsize=(6,4))
plt.bar(metrics, values)
plt.ylim(0, 1.05)
plt.ylabel("Score")
plt.title("Performance metrics of CNN-LSTM model")

for i, v in enumerate(values):
    plt.text(i, v + 0.02, f"{v:.2f}", ha="center")

plt.tight_layout()
plt.show()
