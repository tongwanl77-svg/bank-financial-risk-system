
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# ==============================
# 1. 读取数据
# ==============================

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "原始数据" / "application_train.csv"

df = pd.read_csv(DATA_PATH)

# ==============================
# 2. 贷款类型风险分析
# ==============================

print("========== 贷款类型分析 ==========")

loan_result = df.groupby(
    "NAME_CONTRACT_TYPE"
).agg(
    客户总数=("TARGET", "count"),
    还款困难人数=("TARGET", "sum"),
    还款困难比例=("TARGET", "mean")
)

loan_result["还款困难比例"] *= 100

print(loan_result.round(2))


# ==============================
# 3. 职业风险分析
# ==============================

print("\n========== 职业类型分析 ==========")

occupation_result = df.groupby(
    "OCCUPATION_TYPE"
).agg(
    客户总数=("TARGET", "count"),
    还款困难人数=("TARGET", "sum"),
    还款困难比例=("TARGET", "mean")
)

occupation_result["还款困难比例"] *= 100

occupation_result = occupation_result.sort_values(
    "还款困难比例",
    ascending=False
)

print(occupation_result.round(2))


# ==============================
# 4. 绘制贷款类型图
# ==============================

fig, axes = plt.subplots(1, 2, figsize=(15, 5))

sns.barplot(
    data=loan_result.reset_index(),
    x="NAME_CONTRACT_TYPE",
    y="还款困难比例",
    ax=axes[0]
)

axes[0].set_title("Risk Rate by Loan Type")
axes[0].set_ylabel("Risk Rate (%)")


# ==============================
# 5. 绘制职业风险图
# ==============================

sns.barplot(
    data=occupation_result.reset_index(),
    x="OCCUPATION_TYPE",
    y="还款困难比例",
    ax=axes[1]
)

axes[1].set_title("Risk Rate by Occupation")
axes[1].set_ylabel("Risk Rate (%)")
axes[1].tick_params(axis="x", rotation=75)

plt.tight_layout()
plt.show()
