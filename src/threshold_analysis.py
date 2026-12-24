
import pandas as pd
import joblib

from pathlib import Path
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    confusion_matrix
)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models"

# 读取模型及验证集
model = joblib.load(MODEL_DIR / "logistic_model.pkl")

X_valid = pd.read_csv(DATA_DIR / "X_valid_scaled.csv")
y_valid = pd.read_csv(DATA_DIR / "y_valid.csv").squeeze()

# 获取预测概率
y_prob = model.predict_proba(X_valid)[:, 1]

# 比较不同分类阈值
thresholds = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]

results = []

for threshold in thresholds:

    y_pred = (y_prob >= threshold).astype(int)

    results.append({
        "Threshold": threshold,
        "Accuracy": accuracy_score(y_valid, y_pred),
        "Precision": precision_score(
            y_valid, y_pred, zero_division=0
        ),
        "Recall": recall_score(
            y_valid, y_pred, zero_division=0
        ),
        "F1": f1_score(
            y_valid, y_pred, zero_division=0
        ),
        "Predicted_Risk_Count": int(y_pred.sum())
    })

result_df = pd.DataFrame(results)

print("========== 不同阈值下的模型表现 ==========")
print(result_df.round(4).to_string(index=False))

# 保存结果
result_df.to_csv(
    DATA_DIR / "threshold_results.csv",
    index=False
)

print("\n阈值分析完成！")
