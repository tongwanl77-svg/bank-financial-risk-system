
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

# =====================================
# 1. 路径设置
# =====================================

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models"

# =====================================
# 2. 加载预处理器和模型
# =====================================

numeric_imputer = joblib.load(
    MODEL_DIR / "numeric_imputer.pkl"
)

category_imputer = joblib.load(
    MODEL_DIR / "category_imputer.pkl"
)

encoder = joblib.load(
    MODEL_DIR / "encoder.pkl"
)

scaler = joblib.load(
    MODEL_DIR / "scaler.pkl"
)

info = joblib.load(
    MODEL_DIR / "preprocessing_info.pkl"
)

scale_columns = joblib.load(
    MODEL_DIR / "scale_columns.pkl"
)

feature_columns = joblib.load(
    MODEL_DIR / "no_gender_feature_columns.pkl"
)

model = joblib.load(
    MODEL_DIR / "random_forest_no_gender.pkl"
)

# =====================================
# 3. 读取一条原始验证集客户
# =====================================

df = pd.read_csv(
    DATA_DIR / "application_train_fe.csv"
)

from sklearn.model_selection import train_test_split

X = df.drop(columns=["TARGET", "SK_ID_CURR"])
y = df["TARGET"]

_, X_valid, _, y_valid = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

customer = X_valid.iloc[[0]].copy()
actual_label = int(y_valid.iloc[0])

print("客户原始数据读取成功！")
print("实际标签：", actual_label)

# =====================================
# 4. 缺失值处理
# =====================================

numeric_columns = info["numeric_columns"]
category_columns = info["category_columns"]
missing_columns = info["missing_columns"]

for col in missing_columns:
    customer[col + "_MISSING"] = (
        customer[col].isnull().astype(int)
    )

customer[numeric_columns] = numeric_imputer.transform(
    customer[numeric_columns]
)

customer[category_columns] = category_imputer.transform(
    customer[category_columns]
)

# =====================================
# 5. 类别独热编码
# =====================================

encoded = encoder.transform(
    customer[category_columns]
)

encoded_df = pd.DataFrame(
    encoded,
    columns=encoder.get_feature_names_out(category_columns),
    index=customer.index
)

customer = customer.drop(
    columns=category_columns
)

customer = pd.concat(
    [customer, encoded_df],
    axis=1
)

# =====================================
# 6. 标准化
# =====================================

customer[scale_columns] = scaler.transform(
    customer[scale_columns]
)

# =====================================
# 7. 删除性别字段并对齐特征
# =====================================

customer = customer.drop(
    columns=[
        col for col in customer.columns
        if col.startswith("CODE_GENDER_")
    ],
    errors="ignore"
)

customer = customer.reindex(
    columns=feature_columns,
    fill_value=0
)

# =====================================
# 8. 模型预测
# =====================================

probability = model.predict_proba(customer)[0, 1]

if probability < 0.05:
    risk_level = "低风险"
elif probability < 0.10:
    risk_level = "较低风险"
elif probability < 0.15:
    risk_level = "中风险"
elif probability < 0.20:
    risk_level = "较高风险"
else:
    risk_level = "高风险"

print("\n========== 客户风险预测结果 ==========")
print("模型输入特征数量：", customer.shape[1])
print("预测风险概率：", round(probability * 100, 2), "%")
print("风险等级：", risk_level)
print("实际标签：", actual_label)

print("\n预测流程测试完成！")
