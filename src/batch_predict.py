
import pandas as pd
import joblib

from pathlib import Path

# =====================================
# 1. 路径设置
# =====================================

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"

# =====================================
# 2. 加载模型和预处理器
# =====================================

numeric_imputer = joblib.load(
    MODEL_DIR / "numeric_imputer.pkl"
)

category_imputer = joblib.load(
    MODEL_DIR / "category_imputer.pkl"
)

encoder = joblib.load(
    MODEL_DIR / "encoder.pkl"
)

scaler = joblib.load(
    MODEL_DIR / "scaler.pkl"
)

info = joblib.load(
    MODEL_DIR / "preprocessing_info.pkl"
)

scale_columns = joblib.load(
    MODEL_DIR / "scale_columns.pkl"
)

feature_columns = joblib.load(
    MODEL_DIR / "no_gender_feature_columns.pkl"
)

model = joblib.load(
    MODEL_DIR / "random_forest_no_gender.pkl"
)


# =====================================
# 3. 批量数据预处理函数
# =====================================

def preprocess_batch(df):

    customer = df.copy()

    # 删除标签和客户编号
    customer = customer.drop(
        columns=["TARGET", "SK_ID_CURR"],
        errors="ignore"
    )

    # 原始特征列
    raw_columns = info["raw_feature_columns"]

    # 检查上传文件是否包含必要的原始特征
    missing_required = [
        col for col in raw_columns
        if col not in customer.columns
    ]

    if missing_required:
        raise ValueError(
            f"上传文件缺少 {len(missing_required)} 个必要特征字段，"
            f"例如：{missing_required[:10]}。"
            "请上传经过特征工程处理的客户原始特征数据，"
            "不要上传已经生成的预测结果文件。"
        )

    customer = customer.reindex(
        columns=raw_columns
    )

    # 缺失值标记
    numeric_columns = info["numeric_columns"]
    category_columns = info["category_columns"]
    missing_columns = info["missing_columns"]

    for col in missing_columns:
        customer[col + "_MISSING"] = (
            customer[col].isnull().astype(int)
        )

    # 数值填补
    customer[numeric_columns] = numeric_imputer.transform(
        customer[numeric_columns]
    )

    # 类别填补
    customer[category_columns] = category_imputer.transform(
        customer[category_columns]
    )

    # 独热编码
    encoded = encoder.transform(
        customer[category_columns]
    )

    encoded_df = pd.DataFrame(
        encoded,
        columns=encoder.get_feature_names_out(category_columns),
        index=customer.index
    )

    customer = customer.drop(
        columns=category_columns
    )

    customer = pd.concat(
        [customer, encoded_df],
        axis=1
    )

    # 标准化
    customer[scale_columns] = scaler.transform(
        customer[scale_columns]
    )

    # 删除性别特征
    customer = customer.drop(
        columns=[
            col for col in customer.columns
            if col.startswith("CODE_GENDER_")
        ],
        errors="ignore"
    )

    # 对齐模型特征
    customer = customer.reindex(
        columns=feature_columns,
        fill_value=0
    )

    return customer


# =====================================
# 4. 批量预测函数
# =====================================

def predict_batch(df, threshold=0.10):

    customer = preprocess_batch(df)

    probabilities = model.predict_proba(
        customer
    )[:, 1]

    results = pd.DataFrame(index=df.index)

    if "SK_ID_CURR" in df.columns:
        results["客户编号"] = df["SK_ID_CURR"]
    else:
        results["客户编号"] = range(1, len(df) + 1)

    results["违约风险概率"] = probabilities

    results["风险等级"] = pd.cut(
        probabilities,
        bins=[-float("inf"), 0.05, 0.10, 0.15, 0.20, float("inf")],
        labels=["低风险", "较低风险", "中风险", "较高风险", "高风险"],
        right=False
    ).astype(str)

    results["是否超过预警阈值"] = [
        "是" if p >= threshold else "否"
        for p in probabilities
    ]

    return results
