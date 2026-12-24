
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# 1. 读取数据
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "原始数据" / "application_train.csv"

df = pd.read_csv(DATA_PATH)

# 2. 将负数天数转换为年龄
df["AGE"] = -df["DAYS_BIRTH"] / 365

# ==============================
# 分析一：不同性别的还款困难比例
# ==============================

gender_risk = df.groupby("CODE_GENDER")["TARGET"].mean()

print("不同性别的还款困难比例：")
print(gender_risk)

# ==============================
# 分析二：不同年龄段的还款困难比例
# ==============================

df["AGE_GROUP"] = pd.cut(
    df["AGE"],
    bins=[20, 30, 40, 50, 60, 70],
    labels=["20-30岁", "30-40岁", "40-50岁",
            "50-60岁", "60-70岁"],
    right=False
)

age_risk = df.groupby(
    "AGE_GROUP",
    observed=False
)["TARGET"].mean()

print("\n不同年龄段的还款困难比例：")
print(age_risk)

# ==============================
# 分析三：不同收入水平的还款困难比例
# ==============================

df["INCOME_GROUP"] = pd.qcut(
    df["AMT_INCOME_TOTAL"],
    q=5,
    labels=["低收入", "中低收入", "中等收入",
            "中高收入", "高收入"],
    duplicates="drop"
)

income_risk = df.groupby(
    "INCOME_GROUP",
    observed=False
)["TARGET"].mean()

print("\n不同收入水平的还款困难比例：")
print(income_risk)

# ==============================
# 四、进一步统计各分组客户数量
# ==============================

def analyze_group(data, group_column):
    result = data.groupby(
        group_column,
        observed=False
    ).agg(
        客户总数=("TARGET", "count"),
        正常客户数=("TARGET", lambda x: (x == 0).sum()),
        还款困难人数=("TARGET", lambda x: (x == 1).sum()),
        还款困难比例=("TARGET", "mean")
    )

    result["还款困难比例"] = (
        result["还款困难比例"] * 100
    ).round(2)

    print(f"\n========== {group_column} 分组统计 ==========")
    print(result)


analyze_group(df, "CODE_GENDER")
analyze_group(df, "AGE_GROUP")
analyze_group(df, "INCOME_GROUP")

# ==============================
# 绘制图表
# ==============================

fig, axes = plt.subplots(1, 3, figsize=(17, 5))

sns.barplot(
    x=gender_risk.index,
    y=gender_risk.values,
    ax=axes[0]
)
axes[0].set_title("Risk Rate by Gender")
axes[0].set_ylabel("TARGET=1 Rate")

sns.barplot(
    x=age_risk.index,
    y=age_risk.values,
    ax=axes[1]
)
axes[1].set_title("Risk Rate by Age Group")
axes[1].set_ylabel("TARGET=1 Rate")
axes[1].tick_params(axis="x", rotation=30)

sns.barplot(
    x=income_risk.index,
    y=income_risk.values,
    ax=axes[2]
)
axes[2].set_title("Risk Rate by Income Group")
axes[2].set_ylabel("TARGET=1 Rate")
axes[2].tick_params(axis="x", rotation=30)

plt.tight_layout()
plt.show()
