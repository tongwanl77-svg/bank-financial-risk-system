
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"

# 1. 读取原始特征工程数据
df = pd.read_csv(
    DATA_DIR / "application_train_fe.csv"
)

# 2. 按之前相同的方式拆分验证集
y = df["TARGET"]
X = df.drop(columns=["TARGET", "SK_ID_CURR"])

_, X_valid, _, y_valid = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 3. 构建验证集分析数据
valid_df = X_valid.copy()
valid_df["TARGET"] = y_valid.values

# 4. 需要分析的类别字段
category_columns = [
    "NAME_CONTRACT_TYPE",
    "NAME_INCOME_TYPE",
    "NAME_EDUCATION_TYPE",
    "OCCUPATION_TYPE"
]

# 5. 逐个字段计算实际风险率
for column in category_columns:

    print(f"\n========== {column} 实际风险率 ==========")

    temp = valid_df[[column, "TARGET"]].copy()

    temp[column] = temp[column].fillna("Missing")

    result = temp.groupby(
        column,
        observed=False
    ).agg(
        Customer_Count=("TARGET", "count"),
        Actual_Risk_Count=("TARGET", "sum"),
        Actual_Risk_Rate=("TARGET", "mean")
    ).reset_index()

    result["Actual_Risk_Rate"] *= 100

    result = result.sort_values(
        "Actual_Risk_Rate",
        ascending=False
    )

    print(result.round(2).to_string(index=False))

    # 保存结果
    result.to_csv(
        DATA_DIR / f"{column.lower()}_default_rate.csv",
        index=False,
        encoding="utf-8-sig"
    )

print("\n各类别实际风险率分析完成！")
