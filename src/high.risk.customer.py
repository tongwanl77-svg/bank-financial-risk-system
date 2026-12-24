
import pandas as pd
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models"

# 1. 读取原始特征工程数据
df = pd.read_csv(
    DATA_DIR / "application_train_fe.csv"
)

# 2. 按之前相同的方式重新拆分数据
y = df["TARGET"]
X = df.drop(columns=["TARGET", "SK_ID_CURR"])

_, X_valid_original, _, y_valid = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 3. 读取优化后的随机森林模型
model = joblib.load(
    MODEL_DIR / "random_forest_model_tuned.pkl"
)

# 4. 读取已经编码的验证集
X_valid_encoded = pd.read_csv(
    DATA_DIR / "X_valid_encoded.csv"
)

# 5. 预测风险概率
risk_probability = model.predict_proba(
    X_valid_encoded
)[:, 1]

# 6. 建立客户分析表
risk_df = X_valid_original.copy()

risk_df["TARGET"] = y_valid.values
risk_df["Risk_Probability"] = risk_probability

# 7. 按预测风险分成10组
risk_df["Risk_Group"] = pd.qcut(
    risk_df["Risk_Probability"],
    q=10,
    labels=False,
    duplicates="drop"
)

# 8. 提取最高风险组和最低风险组
low_risk = risk_df[
    risk_df["Risk_Group"] == risk_df["Risk_Group"].min()
]

high_risk = risk_df[
    risk_df["Risk_Group"] == risk_df["Risk_Group"].max()
]

# 9. 数值型特征比较
numeric_columns = [
    "DAYS_BIRTH",
    "AMT_INCOME_TOTAL",
    "AMT_CREDIT",
    "AMT_ANNUITY",
    "DAYS_EMPLOYED",
    "EXT_SOURCE_1",
    "EXT_SOURCE_2",
    "EXT_SOURCE_3"
]

print("\n========== 高低风险客户数值特征比较 ==========")

comparison = pd.DataFrame({
    "Low_Risk_Mean": low_risk[numeric_columns].mean(),
    "High_Risk_Mean": high_risk[numeric_columns].mean()
})

print(comparison.round(2).to_string())

# 10. 类别型特征比较
category_columns = [
    "NAME_CONTRACT_TYPE",
    "NAME_INCOME_TYPE",
    "NAME_EDUCATION_TYPE",
    "OCCUPATION_TYPE"
]

print("\n========== 高风险客户类别特征分布 ==========")

for column in category_columns:

    print(f"\n--- {column} ---")

    distribution = high_risk[column].value_counts(
        normalize=True,
        dropna=False
    ).head(10) * 100

    print(distribution.round(2).to_string())

# 11. 实际风险率比较
print("\n========== 两组客户实际风险情况 ==========")

print(
    "低风险组客户数量：",
    len(low_risk)
)

print(
    "低风险组实际风险率：",
    round(low_risk["TARGET"].mean() * 100, 2),
    "%"
)

print(
    "高风险组客户数量：",
    len(high_risk)
)

print(
    "高风险组实际风险率：",
    round(high_risk["TARGET"].mean() * 100, 2),
    "%"
)

# 12. 保存结果
comparison.to_csv(
    DATA_DIR / "high_low_risk_comparison.csv",
    encoding="utf-8-sig"
)

print("\n高风险客户画像分析完成！")
