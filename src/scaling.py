
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler
import joblib
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"

# 读取独热编码后的数据
X_train = pd.read_csv(DATA_DIR / "X_train_encoded.csv")
X_valid = pd.read_csv(DATA_DIR / "X_valid_encoded.csv")

print("训练集规模：", X_train.shape)
print("验证集规模：", X_valid.shape)

# 找出需要标准化的非二元数值特征
scale_columns = [
    col for col in X_train.columns
    if X_train[col].nunique() > 2
]

print("\n需要标准化的特征数量：", len(scale_columns))

# 只在训练集上拟合标准化器
scaler = StandardScaler()

X_train[scale_columns] = scaler.fit_transform(
    X_train[scale_columns]
)

# 验证集使用训练集计算出的标准化参数
X_valid[scale_columns] = scaler.transform(
    X_valid[scale_columns]
)

# 保存结果
X_train.to_csv(
    DATA_DIR / "X_train_scaled.csv",
    index=False
)

X_valid.to_csv(
    DATA_DIR / "X_valid_scaled.csv",
    index=False
)

print("\n========== 标准化结果 ==========")
print("训练集最终规模：", X_train.shape)
print("验证集最终规模：", X_valid.shape)
print("训练集缺失值：", X_train.isnull().sum().sum())
print("验证集缺失值：", X_valid.isnull().sum().sum())

print("\n标准化后部分特征统计：")
print(X_train[scale_columns[:5]].describe().loc[["mean", "std"]])

print("\n标准化完成！")
# =====================================
# 保存标准化器和最终特征顺序
# =====================================

MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

joblib.dump(
    scaler,
    MODEL_DIR / "scaler.pkl"
)

joblib.dump(
    scale_columns,
    MODEL_DIR / "scale_columns.pkl"
)

# 保存完整320维特征名称
feature_columns = X_train.columns.tolist()

joblib.dump(
    feature_columns,
    MODEL_DIR / "feature_columns.pkl"
)

# 删除性别字段，得到最终模型的317维特征
no_gender_columns = [
    col for col in feature_columns
    if not col.startswith("CODE_GENDER_")
]

joblib.dump(
    no_gender_columns,
    MODEL_DIR / "no_gender_feature_columns.pkl"
)

print("\n标准化器保存完成！")
print("完整特征数量：", len(feature_columns))
print("删除性别后的特征数量：", len(no_gender_columns))