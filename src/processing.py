
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer

# =====================================
# 1. 读取特征工程后的数据
# =====================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    BASE_DIR / "data" / "processed"
    / "application_train_fe.csv"
)

df = pd.read_csv(DATA_PATH)

print("读取数据规模：", df.shape)

# =====================================
# 2. 分离特征和标签
# =====================================

# 客户ID不参与模型训练
X = df.drop(
    columns=["TARGET", "SK_ID_CURR"]
)

y = df["TARGET"]

print("特征数量：", X.shape[1])
print("标签数量：", len(y))

# =====================================
# 3. 划分训练集和验证集
# =====================================

X_train, X_valid, y_train, y_valid = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\n训练集规模：", X_train.shape)
print("验证集规模：", X_valid.shape)

# =====================================
# 4. 区分数值型和类别型字段
# =====================================

numeric_columns = X_train.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

category_columns = X_train.select_dtypes(
    include=["object"]
).columns.tolist()

print("\n数值型字段数量：", len(numeric_columns))
print("类别型字段数量：", len(category_columns))

# =====================================
# 5. 增加缺失标记
# =====================================

missing_columns = X_train.columns[
    X_train.isnull().any()
].tolist()

for col in missing_columns:
    X_train[col + "_MISSING"] = (
        X_train[col].isnull().astype(int)
    )

    X_valid[col + "_MISSING"] = (
        X_valid[col].isnull().astype(int)
    )

print("\n新增缺失标记数量：", len(missing_columns))

# =====================================
# 6. 数值型缺失值填补
# =====================================

numeric_imputer = SimpleImputer(
    strategy="median"
)

X_train[numeric_columns] = numeric_imputer.fit_transform(
    X_train[numeric_columns]
)

X_valid[numeric_columns] = numeric_imputer.transform(
    X_valid[numeric_columns]
)

# =====================================
# 7. 类别型缺失值填补
# =====================================

category_imputer = SimpleImputer(
    strategy="most_frequent"
)

if category_columns:
    X_train[category_columns] = category_imputer.fit_transform(
        X_train[category_columns]
    )

    X_valid[category_columns] = category_imputer.transform(
        X_valid[category_columns]
    )

# =====================================
# 8. 检查填补结果
# =====================================

print("\n========== 缺失值检查 ==========")

print("训练集剩余缺失值：", X_train.isnull().sum().sum())
print("验证集剩余缺失值：", X_valid.isnull().sum().sum())

print("\n训练集最终规模：", X_train.shape)
print("验证集最终规模：", X_valid.shape)

# =====================================
# 9. 保存处理结果
# =====================================

OUTPUT_DIR = BASE_DIR / "data" / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

X_train.to_csv(
    OUTPUT_DIR / "X_train.csv",
    index=False
)

X_valid.to_csv(
    OUTPUT_DIR / "X_valid.csv",
    index=False
)

y_train.to_csv(
    OUTPUT_DIR / "y_train.csv",
    index=False
)

y_valid.to_csv(
    OUTPUT_DIR / "y_valid.csv",
    index=False
)

print("\n数据预处理第一阶段完成！")
# =====================================
# 10. 保存缺失值处理器及字段信息
# =====================================

MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

joblib.dump(
    numeric_imputer,
    MODEL_DIR / "numeric_imputer.pkl"
)

joblib.dump(
    category_imputer,
    MODEL_DIR / "category_imputer.pkl"
)

preprocessing_info = {
    "numeric_columns": numeric_columns,
    "category_columns": category_columns,
    "missing_columns": missing_columns,
    "raw_feature_columns": X.columns.tolist()
}

joblib.dump(
    preprocessing_info,
    MODEL_DIR / "preprocessing_info.pkl"
)

print("\n缺失值处理器保存完成！")