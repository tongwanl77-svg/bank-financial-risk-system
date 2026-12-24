
import pandas as pd
import joblib

from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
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

# 1. 读取数据
X_train = pd.read_csv(DATA_DIR / "X_train_encoded.csv")
X_valid = pd.read_csv(DATA_DIR / "X_valid_encoded.csv")

y_train = pd.read_csv(DATA_DIR / "y_train.csv").squeeze()
y_valid = pd.read_csv(DATA_DIR / "y_valid.csv").squeeze()

print("训练集：", X_train.shape)
print("验证集：", X_valid.shape)

# 2. 创建随机森林
model = RandomForestClassifier(
    n_estimators=100,
    max_features="sqrt",
    class_weight="balanced_subsample",
    random_state=42,
    n_jobs=-1
)

# 3. 设置参数搜索范围
param_grid = {
    "max_depth": [10, 12, 16],
    "min_samples_leaf": [50, 100]
}

# 4. 交叉验证
cv = StratifiedKFold(
    n_splits=2,
    shuffle=True,
    random_state=42
)

grid_search = GridSearchCV(
    estimator=model,
    param_grid=param_grid,
    scoring="roc_auc",
    cv=cv,
    n_jobs=1,
    verbose=2
)

# 5. 开始搜索
print("\n开始随机森林参数优化...")

grid_search.fit(X_train, y_train)

print("\n========== 参数优化结果 ==========")
print("最佳参数：", grid_search.best_params_)
print("交叉验证最佳ROC-AUC：", grid_search.best_score_)

# 6. 验证集评估
best_model = grid_search.best_estimator_

y_pred = best_model.predict(X_valid)
y_prob = best_model.predict_proba(X_valid)[:, 1]

print("\n========== 优化后随机森林评估 ==========")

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

# 7. 保存模型
joblib.dump(
    best_model,
    MODEL_DIR / "random_forest_model_tuned.pkl"
)

print("\n随机森林参数优化完成！")
