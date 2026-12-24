
import pandas as pd
import joblib
from pathlib import Path
from sklearn.preprocessing import OneHotEncoder

# =====================================
# 1. 读取处理后的数据
# =====================================

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"

X_train = pd.read_csv(DATA_DIR / "X_train.csv")
X_valid = pd.read_csv(DATA_DIR / "X_valid.csv")

print("训练集原始规模：", X_train.shape)
print("验证集原始规模：", X_valid.shape)

# =====================================
# 2. 找到类别型字段
# =====================================

category_columns = X_train.select_dtypes(
    include=["object"]
).columns.tolist()

print("\n类别型字段数量：", len(category_columns))
print(category_columns)

# =====================================
# 3. 独热编码
# =====================================

encoder = OneHotEncoder(
    handle_unknown="ignore",
    sparse_output=False
)

train_encoded = encoder.fit_transform(
    X_train[category_columns]
)

valid_encoded = encoder.transform(
    X_valid[category_columns]
)

encoded_columns = encoder.get_feature_names_out(
    category_columns
)

train_encoded_df = pd.DataFrame(
    train_encoded,
    columns=encoded_columns,
    index=X_train.index
)

valid_encoded_df = pd.DataFrame(
    valid_encoded,
    columns=encoded_columns,
    index=X_valid.index
)

# =====================================
# 4. 删除原类别字段并拼接
# =====================================

X_train = X_train.drop(columns=category_columns)
X_valid = X_valid.drop(columns=category_columns)

X_train = pd.concat(
    [X_train, train_encoded_df],
    axis=1
)

X_valid = pd.concat(
    [X_valid, valid_encoded_df],
    axis=1
)

# =====================================
# 5. 检查编码结果
# =====================================

print("\n========== 编码结果 ==========")

print("训练集最终规模：", X_train.shape)
print("验证集最终规模：", X_valid.shape)

print("训练集是否还有非数值字段：",
      len(X_train.select_dtypes(include=["object"]).columns))

print("验证集是否还有非数值字段：",
      len(X_valid.select_dtypes(include=["object"]).columns))

print("训练集缺失值：", X_train.isnull().sum().sum())
print("验证集缺失值：", X_valid.isnull().sum().sum())

# =====================================
# 6. 保存编码后的数据
# =====================================

X_train.to_csv(
    DATA_DIR / "X_train_encoded.csv",
    index=False
)

X_valid.to_csv(
    DATA_DIR / "X_valid_encoded.csv",
    index=False
)

print("\n类别编码完成！")
# =====================================
# 7. 保存编码器
# =====================================

MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

joblib.dump(
    encoder,
    MODEL_DIR / "encoder.pkl"
)

joblib.dump(
    category_columns,
    MODEL_DIR / "encoding_columns.pkl"
)

joblib.dump(
    encoded_columns.tolist(),
    MODEL_DIR / "encoded_columns.pkl"
)

print("\n独热编码器保存完成！")