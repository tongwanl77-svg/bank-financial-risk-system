
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"

# 读取特征重要性
df = pd.read_csv(
    DATA_DIR / "random_forest_importance.csv"
)

# 取前20个特征
top20 = df.head(20).sort_values(
    by="Importance",
    ascending=True
)

# 中文显示设置
plt.rcParams["font.sans-serif"] = [
    "SimHei", "Microsoft YaHei"
]
plt.rcParams["axes.unicode_minus"] = False

# 绘制横向柱状图
plt.figure(figsize=(11, 8))

plt.barh(
    top20["Feature"],
    top20["Importance"]
)

plt.xlabel("Feature Importance")
plt.ylabel("Feature")
plt.title("Top 20 Random Forest Feature Importance")

plt.grid(axis="x", alpha=0.3)
plt.tight_layout()

plt.savefig(
    DATA_DIR / "feature_importance_top20.png",
    dpi=300
)

plt.show()

print("特征重要性可视化完成！")
