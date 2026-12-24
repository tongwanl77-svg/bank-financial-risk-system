
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.metrics import (
    brier_score_loss,
    log_loss,
    roc_auc_score
)
from sklearn.calibration import calibration_curve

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

# 2. 读取校准前后模型
original_model = joblib.load(
    MODEL_DIR / "random_forest_model_tuned.pkl"
)

calibrated_model = joblib.load(
    MODEL_DIR / "random_forest_calibrated.pkl"
)

# 3. 分别预测概率
prob_original = original_model.predict_proba(
    X_valid
)[:, 1]

prob_calibrated = calibrated_model.predict_proba(
    X_valid
)[:, 1]

# 4. 计算评价指标
models = {
    "Original Random Forest": prob_original,
    "Calibrated Random Forest": prob_calibrated
}

print("\n========== 校准前后模型对比 ==========")

results = []

for name, probability in models.items():

    results.append({
        "Model": name,
        "Brier_Score": brier_score_loss(
            y_valid, probability
        ),
        "Log_Loss": log_loss(
            y_valid, probability
        ),
        "ROC_AUC": roc_auc_score(
            y_valid, probability
        )
    })

result_df = pd.DataFrame(results)

print(result_df.round(6).to_string(index=False))

# 5. 计算校准曲线
prob_true_original, prob_pred_original = calibration_curve(
    y_valid,
    prob_original,
    n_bins=10,
    strategy="quantile"
)

prob_true_calibrated, prob_pred_calibrated = calibration_curve(
    y_valid,
    prob_calibrated,
    n_bins=10,
    strategy="quantile"
)

# 6. 绘制校准曲线
plt.figure(figsize=(9, 7))

plt.plot(
    prob_pred_original,
    prob_true_original,
    marker="o",
    label="Original Random Forest"
)

plt.plot(
    prob_pred_calibrated,
    prob_true_calibrated,
    marker="s",
    label="Calibrated Random Forest"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Perfect Calibration"
)

plt.xlabel("Mean Predicted Probability")
plt.ylabel("Actual Positive Rate")
plt.title("Calibration Curve Comparison")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    DATA_DIR / "calibration_comparison.png",
    dpi=300
)

plt.show()

# 7. 保存指标
result_df.to_csv(
    DATA_DIR / "calibration_model_comparison.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n校准前后模型比较完成！")
