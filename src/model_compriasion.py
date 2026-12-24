
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.metrics import (
    roc_curve,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score
)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models"

# 1. 读取数据
X_train = pd.read_csv(DATA_DIR / "X_train_encoded.csv")
X_valid = pd.read_csv(DATA_DIR / "X_valid_encoded.csv")
X_valid_scaled = pd.read_csv(DATA_DIR / "X_valid_scaled.csv")

y_valid = pd.read_csv(
    DATA_DIR / "y_valid.csv"
).squeeze()

# 2. 加载三个模型
logistic_model = joblib.load(
    MODEL_DIR / "logistic_model.pkl"
)

decision_tree_model = joblib.load(
    MODEL_DIR / "decision_tree_model.pkl"
)

random_forest_model = joblib.load(
    MODEL_DIR / "random_forest_model.pkl"
)

# 3. 获取预测概率
models = {
    "Logistic Regression": (
        logistic_model,
        X_valid_scaled
    ),
    "Decision Tree": (
        decision_tree_model,
        X_valid
    ),
    "Random Forest": (
        random_forest_model,
        X_valid
    )
}

plt.figure(figsize=(9, 7))

results = []

for name, (model, X) in models.items():

    y_prob = model.predict_proba(X)[:, 1]
    y_pred = model.predict(X)

    # ROC曲线
    fpr, tpr, thresholds = roc_curve(
        y_valid, y_prob
    )

    auc_score = roc_auc_score(
        y_valid, y_prob
    )

    plt.plot(
        fpr,
        tpr,
        label=f"{name} (AUC={auc_score:.4f})"
    )

    results.append({
        "Model": name,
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
        "ROC_AUC": auc_score
    })

# 随机分类器参考线
plt.plot(
    [0, 1], [0, 1],
    linestyle="--",
    label="Random Classifier"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    DATA_DIR / "model_roc_comparison.png",
    dpi=300
)

plt.show()

# 4. 输出模型指标比较表
result_df = pd.DataFrame(results)

print("\n========== 三个模型综合比较 ==========")
print(result_df.round(4).to_string(index=False))

result_df.to_csv(
    DATA_DIR / "model_comparison.csv",
    index=False
)

print("\n模型比较完成！")
