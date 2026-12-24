
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# ==============================
# 1. 读取数据
# ==============================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    BASE_DIR / "data" / "原始数据" / "application_train.csv"
)

df = pd.read_csv(DATA_PATH)

# ==============================
# 2. 构造贷款相关指标
# ==============================

# 贷款金额 / 收入
df["CREDIT_INCOME_RATIO"] = (
    df["AMT_CREDIT"] / df["AMT_INCOME_TOTAL"]
)

# 年金 / 收入
df["ANNUITY_INCOME_RATIO"] = (
    df["AMT_ANNUITY"] / df["AMT_INCOME_TOTAL"]
)

# 检查指标统计情况
print("贷款收入比统计：")
print(df["CREDIT_INCOME_RATIO"].describe())

print("\n年金收入比统计：")
print(df["ANNUITY_INCOME_RATIO"].describe())

# ==============================
# 3. 分组统计函数
# ==============================

def analyze_risk(data, column):

    temp = data[[column, "TARGET"]].dropna().copy()

    temp["GROUP"] = pd.qcut(
        temp[column],
        q=5,
        duplicates="drop"
    )

    result = temp.groupby(
        "GROUP",
        observed=False
    ).agg(
        客户总数=("TARGET", "count"),
        还款困难人数=("TARGET", "sum"),
        还款困难比例=("TARGET", "mean")
    )

    result["还款困难比例"] = (
        result["还款困难比例"] * 100
    ).round(2)

    print(f"\n========== {column} 风险分析 ==========")
    print(result)

    return result


credit_result = analyze_risk(
    df, "CREDIT_INCOME_RATIO"
)

annuity_result = analyze_risk(
    df, "ANNUITY_INCOME_RATIO"
)

# ==============================
# 4. 绘制风险比例图
# ==============================

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

credit_result["还款困难比例"].plot(
    kind="bar",
    ax=axes[0]
)

axes[0].set_title("Risk Rate by Credit-Income Ratio")
axes[0].set_xlabel("Credit-Income Group")
axes[0].set_ylabel("Risk Rate (%)")
axes[0].tick_params(axis="x", rotation=30)

annuity_result["还款困难比例"].plot(
    kind="bar",
    ax=axes[1]
)

axes[1].set_title("Risk Rate by Annuity-Income Ratio")
axes[1].set_xlabel("Annuity-Income Group")
axes[1].set_ylabel("Risk Rate (%)")
axes[1].tick_params(axis="x", rotation=30)

plt.tight_layout()
plt.show()
