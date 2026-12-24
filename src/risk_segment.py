
import pandas as pd
import joblib

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models"

# 1. 读取模型和验证集
model = joblib.load(
    MODEL_DIR / "random_forest_model_tuned.pkl"
)

X_valid = pd.read_csv(
    DATA_DIR / "X_valid_encoded.csv"
)

y_valid = pd.read_csv(
    DATA_DIR / "y_valid.csv"
).squeeze()

# 2. 预测客户风险概率
risk_probability = model.predict_proba(X_valid)[:, 1]

# 3. 构造客户风险分析表
risk_df = pd.DataFrame({
    "Risk_Probability": risk_probability,
    "Actual_Target": y_valid.values
})

# 4. 按预测概率分成10组
risk_df["Risk_Group"] = pd.qcut(
    risk_df["Risk_Probability"],
    q=10,
    labels=[
        "第1组", "第2组", "第3组", "第4组", "第5组",
        "第6组", "第7组", "第8组", "第9组", "第10组"
    ],
    duplicates="drop"
)

# 5. 统计每组客户情况
result = risk_df.groupby(
    "Risk_Group",
    observed=False
).agg(
    Customer_Count=("Actual_Target", "count"),
    Average_Predicted_Risk=("Risk_Probability", "mean"),
    Actual_Risk_Count=("Actual_Target", "sum"),
    Actual_Risk_Rate=("Actual_Target", "mean")
).reset_index()

# 6. 转换为百分比
result["Average_Predicted_Risk"] *= 100
result["Actual_Risk_Rate"] *= 100

print("\n========== 客户风险分层分析 ==========")
print(result.round(2).to_string(index=False))

# 7. 保存分析结果
result.to_csv(
    DATA_DIR / "customer_risk_segmentation.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n客户风险分层分析完成！")
