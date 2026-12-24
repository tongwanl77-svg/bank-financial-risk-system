
import pandas as pd
import numpy as np
from pathlib import Path

# =====================================
# 1. 读取原始数据
# =====================================

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "原始数据" / "application_train.csv"

df = pd.read_csv(DATA_PATH)

print("原始数据规模：", df.shape)

# =====================================
# 2. DAYS_EMPLOYED 特殊值处理
# =====================================

# 创建特殊编码标记
df["DAYS_EMPLOYED_ANOMALY"] = (
    df["DAYS_EMPLOYED"] == 365243
).astype(int)

# 将特殊编码转换为缺失值
df["DAYS_EMPLOYED"] = df["DAYS_EMPLOYED"].replace(
    365243, np.nan
)

print("\n特殊就业编码处理完成")
print(df["DAYS_EMPLOYED_ANOMALY"].value_counts())

# =====================================
# 3. 收入对数特征
# =====================================

df["INCOME_LOG"] = np.log1p(
    df["AMT_INCOME_TOTAL"].clip(lower=0)
)

print("\n收入对数特征创建完成")
print(df[[
    "AMT_INCOME_TOTAL",
    "INCOME_LOG"
]].describe())

# =====================================
# 4. 家庭规模异常标记
# =====================================

df["CHILDREN_ANOMALY"] = (
    df["CNT_CHILDREN"] > 5
).astype(int)

df["FAMILY_SIZE_ANOMALY"] = (
    df["CNT_FAM_MEMBERS"] > 6
).astype(int)

# =====================================
# 5. 社交圈异常标记
# =====================================

social_columns = [
    "OBS_30_CNT_SOCIAL_CIRCLE",
    "DEF_30_CNT_SOCIAL_CIRCLE",
    "OBS_60_CNT_SOCIAL_CIRCLE",
    "DEF_60_CNT_SOCIAL_CIRCLE"
]

for col in social_columns:
    threshold = df[col].quantile(0.999)

    flag_name = col + "_ANOMALY"

    df[flag_name] = (
        df[col] > threshold
    ).astype(int)

    print(
        f"{col} 的99.9%分位数：{threshold}"
    )

# =====================================
# 6. 检查处理结果
# =====================================

print("\n========== 特征处理结果 ==========")

new_columns = [
    "DAYS_EMPLOYED_ANOMALY",
    "INCOME_LOG",
    "CHILDREN_ANOMALY",
    "FAMILY_SIZE_ANOMALY"
] + [
    col + "_ANOMALY"
    for col in social_columns
]

print(df[new_columns].describe().T)

print("\n处理后数据规模：", df.shape)

# =====================================
# 7. 保存第一版特征数据
# =====================================

OUTPUT_DIR = BASE_DIR / "data" / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_PATH = OUTPUT_DIR / "application_train_fe.csv"

df.to_csv(
    OUTPUT_PATH,
    index=False
)

print("\n第一版特征数据已保存：")
print(OUTPUT_PATH)
