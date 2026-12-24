
import pandas as pd
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models"

# 1. 读取原始数据并重新拆分
df = pd.read_csv(
    DATA_DIR / "application_train_fe.csv"
)

y = df["TARGET"]
X = df.drop(columns=["TARGET", "SK_ID_CURR"])

_, X_valid_original, _, y_valid = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 2. 加载模型和编码后的验证集
model = joblib.load(
    MODEL_DIR / "random_forest_model_tuned.pkl"
)

X_valid_encoded = pd.read_csv(
    DATA_DIR / "X_valid_encoded.csv"
)

risk_probability = model.predict_proba(
    X_valid_encoded
)[:, 1]

# 3. 构造分析数据
risk_df = X_valid_original.copy()
risk_df["TARGET"] = y_valid.values
risk_df["Risk_Probability"] = risk_probability

risk_df["Risk_Group"] = pd.qcut(
    risk_df["Risk_Probability"],
    q=10,
    labels=False,
    duplicates="drop"
)

low_risk = risk_df[
    risk_df["Risk_Group"] == risk_df["Risk_Group"].min()
]

high_risk = risk_df[
    risk_df["Risk_Group"] == risk_df["Risk_Group"].max()
]

# 4. 比较类别分布
category_columns = [
    "NAME_CONTRACT_TYPE",
    "NAME_INCOME_TYPE",
    "NAME_EDUCATION_TYPE",
    "OCCUPATION_TYPE"
]

for column in category_columns:

    print(f"\n========== {column} ==========")

    low_pct = (
        low_risk[column]
        .fillna("Missing")
        .value_counts(normalize=True) * 100
    )

    high_pct = (
        high_risk[column]
        .fillna("Missing")
        .value_counts(normalize=True) * 100
    )

    comparison = pd.concat(
        [
            low_pct.rename("Low_Risk_Percent"),
            high_pct.rename("High_Risk_Percent")
        ],
        axis=1
    ).fillna(0)

    comparison["Difference"] = (
        comparison["High_Risk_Percent"]
        - comparison["Low_Risk_Percent"]
    )

    comparison = comparison.sort_values(
        "Difference",
        ascending=False
    )

    print(comparison.round(2).to_string())

# 5. 保存各类别对比结果
print("\n类别型客户画像对比完成！")
