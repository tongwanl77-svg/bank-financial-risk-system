
import pandas as pd
import numpy as np
from pathlib import Path

# ==============================
# 1. 读取数据
# ==============================

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "原始数据" / "application_train.csv"

df = pd.read_csv(DATA_PATH)

print("=" * 60)
print("第一部分：数据基本信息")
print("=" * 60)

print("数据规模：", df.shape)
print("重复记录数量：", df.duplicated().sum())

print("\n数据类型分布：")
print(df.dtypes.value_counts())

# ==============================
# 2. 全部字段缺失值统计
# ==============================

print("\n" + "=" * 60)
print("第二部分：全量缺失值统计")
print("=" * 60)

missing = pd.DataFrame({
    "缺失数量": df.isnull().sum(),
    "缺失比例(%)": df.isnull().mean() * 100
})

missing = missing[missing["缺失数量"] > 0]
missing = missing.sort_values(
    "缺失比例(%)",
    ascending=False
)

print(missing.to_string())

# 保存缺失值报告
missing.to_csv(
    BASE_DIR / "reports" / "missing_report.csv",
    encoding="utf-8-sig"
)

# ==============================
# 3. 数值型字段异常值初步检查
# ==============================

print("\n" + "=" * 60)
print("第三部分：数值型字段统计")
print("=" * 60)

numeric_df = df.select_dtypes(include=np.number)

print(numeric_df.describe().T.to_string())

# ==============================
# 4. 关键业务字段检查
# ==============================

print("\n" + "=" * 60)
print("第四部分：关键字段检查")
print("=" * 60)

key_columns = [
    "AMT_INCOME_TOTAL",
    "AMT_CREDIT",
    "AMT_ANNUITY",
    "DAYS_BIRTH",
    "DAYS_EMPLOYED",
    "CNT_FAM_MEMBERS",
    "CNT_CHILDREN"
]

for col in key_columns:
    print(f"\n字段：{col}")
    print("最小值：", df[col].min())
    print("最大值：", df[col].max())
    print("缺失数量：", df[col].isnull().sum())

# ==============================
# 5. 类别型字段统计
# ==============================

print("\n" + "=" * 60)
print("第五部分：类别型字段统计")
print("=" * 60)

category_df = df.select_dtypes(
    include=["object"]
)

for col in category_df.columns:
    print(f"\n字段：{col}")
    print(df[col].value_counts(dropna=False).head(10))

print("\n数据质量初步检查完成！")
