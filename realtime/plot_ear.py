import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("ear_log.csv", names=["ear"])

plt.figure(figsize=(8,4))
plt.plot(df["ear"], label="EAR")
plt.axhline(0.22, color="red", linestyle="--", label="EAR threshold")

plt.xlabel("Frame")
plt.ylabel("EAR value")
plt.title("EAR variation over time")
plt.legend()
plt.tight_layout()
plt.show()
