
import pandas as pd
from pathlib import Path

# 1. 读取数据
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "原始数据" / "application_train.csv"

df = pd.read_csv(DATA_PATH)

# =====================================
# 2. 检查 DAYS_EMPLOYED 特殊值
# =====================================

print("=" * 50)
print("一、DAYS_EMPLOYED 特殊值检查")
print("=" * 50)

special_count = (df["DAYS_EMPLOYED"] == 365243).sum()

print("特殊编码数量：", special_count)
print("特殊编码占比：", round(special_count / len(df) * 100, 2), "%")

print("\n特殊编码对应的 TARGET 分布：")
print(
    df.loc[
        df["DAYS_EMPLOYED"] == 365243,
        "TARGET"
    ].value_counts()
)

# =====================================
# 3. 检查收入极端值
# =====================================

print("\n" + "=" * 50)
print("二、收入极端值检查")
print("=" * 50)

print(
    df["AMT_INCOME_TOTAL"].quantile(
        [0.90, 0.95, 0.99, 0.995, 0.999]
    )
)

print("\n收入最高的10条记录：")

print(
    df.nlargest(
        10,
        "AMT_INCOME_TOTAL"
    )[
        ["SK_ID_CURR", "AMT_INCOME_TOTAL", "TARGET"]
    ].to_string(index=False)
)

# =====================================
# 4. 检查家庭规模极端值
# =====================================

print("\n" + "=" * 50)
print("三、家庭规模检查")
print("=" * 50)

print("子女数量分布：")
print(df["CNT_CHILDREN"].value_counts().sort_index())

print("\n家庭人数分布：")
print(df["CNT_FAM_MEMBERS"].value_counts().sort_index())

# =====================================
# 5. 检查社交圈异常值
# =====================================

print("\n" + "=" * 50)
print("四、社交圈异常值检查")
print("=" * 50)

social_columns = [
    "OBS_30_CNT_SOCIAL_CIRCLE",
    "DEF_30_CNT_SOCIAL_CIRCLE",
    "OBS_60_CNT_SOCIAL_CIRCLE",
    "DEF_60_CNT_SOCIAL_CIRCLE"
]

for col in social_columns:
    print(f"\n字段：{col}")
    print(df[col].describe(percentiles=[0.90, 0.95, 0.99, 0.999]))

print("\n异常值专项检查完成！")
