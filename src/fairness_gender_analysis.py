
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    roc_auc_score,
    brier_score_loss,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models"

# 1. 读取训练集和验证集
X_train = pd.read_csv(
    DATA_DIR / "X_train_encoded.csv"
)

X_valid = pd.read_csv(
    DATA_DIR / "X_valid_encoded.csv"
)

y_train = pd.read_csv(
    DATA_DIR / "y_train.csv"
).squeeze()

y_valid = pd.read_csv(
    DATA_DIR / "y_valid.csv"
).squeeze()

# 2. 删除性别独热编码字段
gender_columns = [
    col for col in X_train.columns
    if col.startswith("CODE_GENDER_")
]

print("删除的性别字段：", gender_columns)

X_train_no_gender = X_train.drop(
    columns=gender_columns
)

X_valid_no_gender = X_valid.drop(
    columns=gender_columns
)

print("删除前特征数量：", X_train.shape[1])
print("删除后特征数量：", X_train_no_gender.shape[1])

# 3. 读取已经优化的随机森林模型
base_model = joblib.load(
    MODEL_DIR / "random_forest_model_tuned.pkl"
)

# 4. 重新训练不含性别特征的随机森林
# 使用与原实验相同的参数
new_base_model = joblib.load(
    MODEL_DIR / "random_forest_model_tuned.pkl"
)

# 5. 概率校准
calibrated_model = CalibratedClassifierCV(
    estimator=new_base_model,
    method="sigmoid",
    cv=3
)

print("\n开始训练不含性别特征的模型...")

calibrated_model.fit(
    X_train_no_gender,
    y_train
)

# 6. 验证集预测
probability = calibrated_model.predict_proba(
    X_valid_no_gender
)[:, 1]

prediction = (
    probability >= 0.10
).astype(int)

# 7. 整体模型评价
print("\n========== 不含性别特征模型评价 ==========")

print("ROC-AUC：",
      round(roc_auc_score(y_valid, probability), 6))

print("Brier Score：",
      round(brier_score_loss(y_valid, probability), 6))

print("Precision：",
      round(precision_score(y_valid, prediction), 6))

print("Recall：",
      round(recall_score(y_valid, prediction), 6))

print("F1：",
      round(f1_score(y_valid, prediction), 6))

print("混淆矩阵：")
print(confusion_matrix(y_valid, prediction))

# 8. 按性别进行公平性对照
# 性别只用于评估，不输入模型
gender = X_valid["CODE_GENDER_F"].copy() if "CODE_GENDER_F" in X_valid.columns else None

# 从原始验证集恢复性别字段
df = pd.read_csv(
    DATA_DIR / "application_train_fe.csv"
)

from sklearn.model_selection import train_test_split

y = df["TARGET"]
X = df.drop(columns=["TARGET", "SK_ID_CURR"])

_, X_valid_original, _, _ = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

gender = X_valid_original[
    "CODE_GENDER"
].fillna("Missing").reset_index(drop=True)

result = pd.DataFrame({
    "Gender": gender,
    "Actual": y_valid.reset_index(drop=True),
    "Predicted": prediction
})

print("\n========== 不含性别特征的群体指标 ==========")

summary = []

for group, data in result.groupby("Gender"):

    tn, fp, fn, tp = confusion_matrix(
        data["Actual"],
        data["Predicted"],
        labels=[0, 1]
    ).ravel()

    summary.append({
        "Gender": group,
        "Customer_Count": len(data),
        "Actual_Risk_Rate": data["Actual"].mean() * 100,
        "Predicted_Risk_Rate": data["Predicted"].mean() * 100,
        "Precision": precision_score(
            data["Actual"],
            data["Predicted"],
            zero_division=0
        ) * 100,
        "Recall": recall_score(
            data["Actual"],
            data["Predicted"],
            zero_division=0
        ) * 100,
        "FPR": fp / (fp + tn) * 100 if fp + tn > 0 else 0
    })

summary_df = pd.DataFrame(summary)

print(summary_df.round(2).to_string(index=False))

# 9. 保存模型和结果
joblib.dump(
    calibrated_model,
    MODEL_DIR / "random_forest_no_gender.pkl"
)

summary_df.to_csv(
    DATA_DIR / "fairness_without_gender.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n不含性别特征的模型训练与公平性对照完成！")
