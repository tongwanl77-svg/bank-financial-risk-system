
import pandas as pd

from pathlib import Path
from batch_predict import predict_batch

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"

# 读取验证集原始数据
df = pd.read_csv(
    DATA_DIR / "application_train_fe.csv"
)

from sklearn.model_selection import train_test_split

X = df.drop(columns=["TARGET", "SK_ID_CURR"])
y = df["TARGET"]

_, X_valid, _, y_valid = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 取前100条客户测试
test_data = X_valid.iloc[:100].copy()
# 保存真正的客户特征数据，供网页上传测试
test_data.to_csv(
    DATA_DIR / "batch_upload_sample.csv",
    index=False,
    encoding="utf-8-sig"
)
results = predict_batch(test_data)

print("批量预测完成！")
print("预测客户数量：", len(results))
print("\n风险等级统计：")
print(results["风险等级"].value_counts())

print("\n预测结果前10条：")
print(results.head(10))

# 保存结果
results.to_csv(
    DATA_DIR / "batch_prediction_test.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n结果已保存！")
# =====================================
# 单客户与批量预测一致性验证
# =====================================

single_customer = test_data.iloc[[0]].copy()

single_result = predict_batch(single_customer)

batch_probability = results.iloc[0]["违约风险概率"]
single_probability = single_result.iloc[0]["违约风险概率"]

print("\n========== 预测一致性验证 ==========")

print("批量预测概率：", batch_probability)
print("单客户预测概率：", single_probability)

print(
    "是否一致：",
    abs(batch_probability - single_probability) < 1e-8
)