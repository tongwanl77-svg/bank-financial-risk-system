
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# 1. 路径配置
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "原始数据"
REPORT_DIR = BASE_DIR / "reports"

REPORT_DIR.mkdir(exist_ok=True)

# 2. 读取数据
df = pd.read_csv(DATA_DIR / "application_train.csv")

# 3. 中文绘图设置
plt.rcParams["font.sans-serif"] = [
    "Microsoft YaHei",
    "SimHei"
]
plt.rcParams["axes.unicode_minus"] = False

sns.set_theme(style="whitegrid")

# 4. 年龄转换
df["AGE"] = -df["DAYS_BIRTH"] / 365

# 5. 打印基本统计信息
print("客户年龄统计：")
print(df["AGE"].describe())

print("\n客户收入统计：")
print(df["AMT_INCOME_TOTAL"].describe())

print("\n贷款金额统计：")
print(df["AMT_CREDIT"].describe())

print("\n性别分布：")
print(df["CODE_GENDER"].value_counts())

# 6. 年龄分布
plt.figure(figsize=(9, 5))
sns.histplot(df["AGE"], bins=30, kde=True)
plt.title("Customer Age Distribution")
plt.xlabel("Age")
plt.ylabel("Number of Customers")
plt.tight_layout()
plt.savefig(REPORT_DIR / "age_distribution.png")
plt.show()

# 7. 收入分布
plt.figure(figsize=(9, 5))
sns.histplot(
    df["AMT_INCOME_TOTAL"],
    bins=50,
    kde=True
)
plt.title("Customer Income Distribution")
plt.xlabel("Income")
plt.ylabel("Number of Customers")
plt.tight_layout()
plt.savefig(REPORT_DIR / "income_distribution.png")
plt.show()

# 8. 性别分布
plt.figure(figsize=(7, 5))
sns.countplot(
    data=df,
    x="CODE_GENDER"
)
plt.title("Customer Gender Distribution")
plt.xlabel("Gender")
plt.ylabel("Number of Customers")
plt.tight_layout()
plt.savefig(REPORT_DIR / "gender_distribution.png")
plt.show()

print("\n基础EDA完成！")
