
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# 路径配置
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "原始数据" / "application_train.csv"

# 读取数据
df = pd.read_csv(DATA_PATH)

# 计算收入99%分位数
income_99 = df["AMT_INCOME_TOTAL"].quantile(0.99)

print("收入99%分位数：", income_99)

# 统计极端收入客户
outliers = df[df["AMT_INCOME_TOTAL"] > income_99]

print("超过99%分位数的客户数量：", len(outliers))

# 只用于绘图，不修改原始数据
plot_data = df[
    df["AMT_INCOME_TOTAL"] <= income_99
]["AMT_INCOME_TOTAL"]

# 绘图
plt.figure(figsize=(10, 6))

sns.histplot(
    plot_data,
    bins=40,
    kde=True
)

plt.title("Customer Income Distribution (Below 99th Percentile)")
plt.xlabel("Income")
plt.ylabel("Number of Customers")

plt.tight_layout()
plt.show()

# ============================
# 1. TARGET目标变量分布
# ============================

print("\n========== TARGET分布 ==========")

print("客户数量：")
print(df["TARGET"].value_counts())

print("\n客户比例：")
print(df["TARGET"].value_counts(normalize=True))


# ============================
# 2. 缺失值统计
# ============================

print("\n========== 缺失值统计 ==========")

missing = df.isnull().sum()

missing = missing[missing > 0].sort_values(
    ascending=False
)

print(missing.head(20))
