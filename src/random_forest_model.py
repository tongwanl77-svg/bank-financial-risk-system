
import pandas as pd
import joblib

from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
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

# 2. 创建随机森林模型
model = RandomForestClassifier(
    n_estimators=150,
    max_depth=12,
    min_samples_split=100,
    min_samples_leaf=50,
    max_features="sqrt",
    class_weight="balanced_subsample",
    random_state=42,
    n_jobs=-1
)

# 3. 模型训练
print("\n开始训练随机森林模型...")
model.fit(X_train, y_train)

# 4. 预测
y_pred = model.predict(X_valid)
y_prob = model.predict_proba(X_valid)[:, 1]

# 5. 模型评估
print("\n========== 随机森林模型评估 ==========")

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

# 6. 特征重要性
importance_df = pd.DataFrame({
    "Feature": X_train.columns,
    "Importance": model.feature_importances_
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("\n========== TOP 20 特征重要性 ==========")
print(importance_df.head(20).to_string(index=False))

# 保存特征重要性
importance_df.to_csv(
    DATA_DIR / "random_forest_importance.csv",
    index=False
)

# 7. 保存模型
joblib.dump(
    model,
    MODEL_DIR / "random_forest_model.pkl"
)

print("\n随机森林模型训练完成，模型已保存！")
