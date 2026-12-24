
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    brier_score_loss,
    log_loss,
    roc_auc_score
)
from sklearn.calibration import calibration_curve

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models"

# 1. 读取训练集和验证集
X_train = pd.read_csv(DATA_DIR / "X_train_encoded.csv")
X_valid = pd.read_csv(DATA_DIR / "X_valid_encoded.csv")

y_train = pd.read_csv(
    DATA_DIR / "y_train.csv"
).squeeze()

y_valid = pd.read_csv(
    DATA_DIR / "y_valid.csv"
).squeeze()

# 2. 读取已经优化的随机森林模型
base_model = joblib.load(
    MODEL_DIR / "random_forest_model_tuned.pkl"
)

# 3. 创建概率校准模型
calibrated_model = CalibratedClassifierCV(
    estimator=base_model,
    method="sigmoid",
    cv=3
)

# 4. 只使用训练集进行校准
print("开始训练概率校准模型...")

calibrated_model.fit(X_train, y_train)

# 5. 在验证集上预测概率
y_probability = calibrated_model.predict_proba(
    X_valid
)[:, 1]

# 6. 计算评价指标
brier = brier_score_loss(
    y_valid,
    y_probability
)

loss = log_loss(
    y_valid,
    y_probability
)

auc = roc_auc_score(
    y_valid,
    y_probability
)

print("\n========== 概率校准结果 ==========")

print("Brier Score：", round(brier, 6))
print("Log Loss：", round(loss, 6))
print("ROC-AUC：", round(auc, 6))

# 7. 计算校准曲线数据
actual_rate, predicted_mean = calibration_curve(
    y_valid,
    y_probability,
    n_bins=10,
    strategy="quantile"
)

calibration_result = pd.DataFrame({
    "Mean_Predicted_Probability": predicted_mean,
    "Actual_Risk_Rate": actual_rate
})

print("\n========== 校准分组结果 ==========")
print(
    (calibration_result * 100)
    .round(2)
    .to_string(index=False)
)

# 8. 保存校准模型和结果
joblib.dump(
    calibrated_model,
    MODEL_DIR / "random_forest_calibrated.pkl"
)

calibration_result.to_csv(
    DATA_DIR / "calibration_result.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n概率校准模型训练完成！")
