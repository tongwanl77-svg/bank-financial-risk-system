
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"

# 1. 读取风险分层结果
df = pd.read_csv(
    DATA_DIR / "customer_risk_segmentation.csv"
)

# 2. 设置中文字体
plt.rcParams["font.sans-serif"] = [
    "SimHei", "Microsoft YaHei"
]
plt.rcParams["axes.unicode_minus"] = False

# 3. 绘制实际风险率
plt.figure(figsize=(10, 6))

bars = plt.bar(
    df["Risk_Group"].astype(str),
    df["Actual_Risk_Rate"]
)

plt.xlabel("Customer Risk Group")
plt.ylabel("Actual Risk Rate (%)")
plt.title("Actual Risk Rate by Customer Risk Group")

# 显示柱状图数值
for bar, value in zip(bars, df["Actual_Risk_Rate"]):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.3,
        f"{value:.2f}%",
        ha="center",
        fontsize=9
    )

plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

# 4. 保存图片
plt.savefig(
    DATA_DIR / "risk_segmentation_chart.png",
    dpi=300
)

plt.show()

print("客户风险分层图生成完成！")
