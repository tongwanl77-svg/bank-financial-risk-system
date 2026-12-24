
import pandas as pd
import joblib

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models"

# 1. 读取验证集
X_valid = pd.read_csv(
    DATA_DIR / "X_valid_encoded.csv"
)

y_valid = pd.read_csv(
    DATA_DIR / "y_valid.csv"
).squeeze()

# 2. 读取校准后的模型
model = joblib.load(
    MODEL_DIR / "random_forest_calibrated.pkl"
)

# 3. 获取预测概率
probability = model.predict_proba(X_valid)[:, 1]

# 4. 设置新的分类阈值
thresholds = [
    0.03, 0.05, 0.08, 0.10,
    0.12, 0.15, 0.18, 0.20
]

results = []

for threshold in thresholds:

    prediction = (
        probability >= threshold
    ).astype(int)

    results.append({
        "Threshold": threshold,
        "Accuracy": accuracy_score(
            y_valid, prediction
        ),
        "Precision": precision_score(
            y_valid, prediction, zero_division=0
        ),
        "Recall": recall_score(
            y_valid, prediction, zero_division=0
        ),
        "F1": f1_score(
            y_valid, prediction, zero_division=0
        ),
        "Predicted_Risk_Count": prediction.sum()
    })

result_df = pd.DataFrame(results)

print("\n========== 校准随机森林阈值分析 ==========")
print(result_df.round(4).to_string(index=False))

# 5. 保存结果
result_df.to_csv(
    DATA_DIR / "calibrated_threshold_analysis.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n校准后阈值分析完成！")

# 6. 输出0.10阈值的混淆矩阵
prediction = (probability >= 0.10).astype(int)

print("\n========== 阈值0.10混淆矩阵 ==========")
print(confusion_matrix(y_valid, prediction))
