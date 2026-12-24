
import pandas as pd
from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"

# 1. 读取数据
X_train = pd.read_csv(DATA_DIR / "X_train_scaled.csv")
X_valid = pd.read_csv(DATA_DIR / "X_valid_scaled.csv")

y_train = pd.read_csv(DATA_DIR / "y_train.csv").squeeze()
y_valid = pd.read_csv(DATA_DIR / "y_valid.csv").squeeze()

print("训练集：", X_train.shape)
print("验证集：", X_valid.shape)

# 2. 创建逻辑回归模型
model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    random_state=42,
    solver="lbfgs"
)

# 3. 模型训练
print("\n开始训练逻辑回归模型...")
model.fit(X_train, y_train)

# 4. 预测
y_pred = model.predict(X_valid)
y_prob = model.predict_proba(X_valid)[:, 1]

# 5. 模型评估
print("\n========== 逻辑回归模型评估 ==========")

print("Accuracy：", accuracy_score(y_valid, y_pred))
print("Precision：", precision_score(y_valid, y_pred, zero_division=0))
print("Recall：", recall_score(y_valid, y_pred, zero_division=0))
print("F1：", f1_score(y_valid, y_pred, zero_division=0))
print("ROC-AUC：", roc_auc_score(y_valid, y_prob))

print("\n混淆矩阵：")
print(confusion_matrix(y_valid, y_pred))

print("\n分类报告：")
print(classification_report(y_valid, y_pred, zero_division=0))

# 6. 保存模型
import joblib

MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)

joblib.dump(model, MODEL_DIR / "logistic_model.pkl")

print("\n逻辑回归模型训练完成，模型已保存！")
