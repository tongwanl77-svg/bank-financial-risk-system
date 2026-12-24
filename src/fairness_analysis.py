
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
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models"

# 1. 读取原始特征工程数据，恢复验证集性别信息
df = pd.read_csv(
    DATA_DIR / "application_train_fe.csv"
)

y = df["TARGET"]
X = df.drop(columns=["TARGET", "SK_ID_CURR"])

_, X_valid_original, _, y_valid_original = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 2. 读取编码后的验证集
X_valid = pd.read_csv(
    DATA_DIR / "X_valid_encoded.csv"
)

y_valid = pd.read_csv(
    DATA_DIR / "y_valid.csv"
).squeeze()

# 3. 读取校准模型
model = joblib.load(
    MODEL_DIR / "random_forest_calibrated.pkl"
)

# 4. 获取预测概率
probability = model.predict_proba(X_valid)[:, 1]

# 暂时使用0.10作为筛查阈值
threshold = 0.10

prediction = (probability >= threshold).astype(int)

# 5. 恢复性别字段
gender = X_valid_original["CODE_GENDER"].reset_index(drop=True)

result = pd.DataFrame({
    "Gender": gender.fillna("Missing").values,
    "Actual": y_valid.reset_index(drop=True).values,
    "Predicted": prediction
})

# 6. 分组计算评价指标
print("\n========== 不同性别客户公平性分析 ==========")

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
        "Actual_Risk_Rate": data["Actual"].mean(),
        "Predicted_Risk_Rate": data["Predicted"].mean(),
        "Precision": precision_score(
            data["Actual"],
            data["Predicted"],
            zero_division=0
        ),
        "Recall": recall_score(
            data["Actual"],
            data["Predicted"],
            zero_division=0
        ),
        "FPR": fp / (fp + tn) if fp + tn > 0 else 0,
        "F1": f1_score(
            data["Actual"],
            data["Predicted"],
            zero_division=0
        )
    })

summary_df = pd.DataFrame(summary)

# 百分比格式化
percentage_columns = [
    "Actual_Risk_Rate",
    "Predicted_Risk_Rate",
    "Precision",
    "Recall",
    "FPR",
    "F1"
]

summary_df[percentage_columns] *= 100

print(summary_df.round(2).to_string(index=False))

# 7. 保存结果
summary_df.to_csv(
    DATA_DIR / "fairness_analysis.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n公平性分析完成！")
