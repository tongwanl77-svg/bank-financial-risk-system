
import pandas as pd
import joblib

from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, GridSearchCV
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
MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)

# 1. 读取训练集和验证集
X_train = pd.read_csv(DATA_DIR / "X_train_scaled.csv")
X_valid = pd.read_csv(DATA_DIR / "X_valid_scaled.csv")

y_train = pd.read_csv(DATA_DIR / "y_train.csv").squeeze()
y_valid = pd.read_csv(DATA_DIR / "y_valid.csv").squeeze()

# 2. 定义模型
model = LogisticRegression(
    max_iter=1500,
    class_weight="balanced",
    solver="lbfgs",
    random_state=42
)

# 3. 设置参数搜索范围
param_grid = {
    "C": [0.01, 0.1, 1, 10]
}

# 4. 交叉验证
cv = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=42
)

grid_search = GridSearchCV(
    estimator=model,
    param_grid=param_grid,
    scoring="roc_auc",
    cv=cv,
    n_jobs=-1,
    verbose=2
)

print("开始逻辑回归参数优化...")

grid_search.fit(X_train, y_train)

# 5. 输出最佳参数
print("\n========== 参数优化结果 ==========")

print("最佳参数：", grid_search.best_params_)
print("交叉验证最佳ROC-AUC：", grid_search.best_score_)

# 6. 使用最佳模型在验证集评估
best_model = grid_search.best_estimator_

y_pred = best_model.predict(X_valid)
y_prob = best_model.predict_proba(X_valid)[:, 1]

print("\n========== 优化后模型评估 ==========")

print("Accuracy：", accuracy_score(y_valid, y_pred))
print("Precision：", precision_score(
    y_valid, y_pred, zero_division=0
))
print("Recall：", recall_score(
    y_valid, y_pred, zero_division=0
))
print("F1：", f1_score(
    y_valid, y_pred, zero_division=0
))
print("ROC-AUC：", roc_auc_score(y_valid, y_prob))

print("\n混淆矩阵：")
print(confusion_matrix(y_valid, y_pred))

print("\n分类报告：")
print(classification_report(
    y_valid, y_pred, zero_division=0
))

# 7. 保存优化模型
joblib.dump(
    best_model,
    MODEL_DIR / "logistic_model_tuned.pkl"
)

print("\n逻辑回归参数优化完成！")
