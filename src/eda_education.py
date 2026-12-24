
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# 1. 读取数据
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "原始数据" / "application_train.csv"

df = pd.read_csv(DATA_PATH)


# 2. 定义通用风险分析函数
def analyze_category(data, column):

    result = data.groupby(
        column,
        dropna=False
    ).agg(
        客户总数=("TARGET", "count"),
        正常客户数=("TARGET", lambda x: (x == 0).sum()),
        还款困难人数=("TARGET", "sum"),
        还款困难比例=("TARGET", "mean")
    )

    result["还款困难比例"] *= 100

    result = result.sort_values(
        "还款困难比例",
        ascending=False
    )

    print(f"\n========== {column} 分析 ==========")
    print(result.round(2))

    return result


# 3. 教育程度分析
education_result = analyze_category(
    df,
    "NAME_EDUCATION_TYPE"
)


# 4. 收入来源分析
income_type_result = analyze_category(
    df,
    "NAME_INCOME_TYPE"
)


# 5. 绘制图表
fig, axes = plt.subplots(1, 2, figsize=(15, 6))

sns.barplot(
    data=education_result.reset_index(),
    x="NAME_EDUCATION_TYPE",
    y="还款困难比例",
    ax=axes[0]
)

axes[0].set_title("Risk Rate by Education")
axes[0].set_ylabel("Risk Rate (%)")
axes[0].tick_params(axis="x", rotation=40)


sns.barplot(
    data=income_type_result.reset_index(),
    x="NAME_INCOME_TYPE",
    y="还款困难比例",
    ax=axes[1]
)

axes[1].set_title("Risk Rate by Income Type")
axes[1].set_ylabel("Risk Rate (%)")
axes[1].tick_params(axis="x", rotation=45)

plt.tight_layout()
plt.show()
