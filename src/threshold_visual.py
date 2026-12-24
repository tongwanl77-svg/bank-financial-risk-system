
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"

df = pd.read_csv(DATA_DIR / "threshold_results.csv")

plt.rcParams["font.sans-serif"] = [
    "SimHei", "Microsoft YaHei"
]
plt.rcParams["axes.unicode_minus"] = False

# 图1：Precision、Recall、F1变化曲线
plt.figure(figsize=(9, 5))

plt.plot(
    df["Threshold"], df["Precision"],
    marker="o", label="Precision"
)

plt.plot(
    df["Threshold"], df["Recall"],
    marker="s", label="Recall"
)

plt.plot(
    df["Threshold"], df["F1"],
    marker="^", label="F1"
)

plt.xlabel("Classification Threshold")
plt.ylabel("Score")
plt.title("Performance under Different Thresholds")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    DATA_DIR / "threshold_performance.png",
    dpi=300
)

plt.show()

# 图2：预测高风险客户数量
plt.figure(figsize=(9, 5))

plt.plot(
    df["Threshold"],
    df["Predicted_Risk_Count"],
    marker="o"
)

plt.xlabel("Classification Threshold")
plt.ylabel("Predicted High-risk Customers")
plt.title("Predicted Risk Customers under Different Thresholds")
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    DATA_DIR / "threshold_risk_count.png",
    dpi=300
)

plt.show()

print("阈值可视化完成！")
