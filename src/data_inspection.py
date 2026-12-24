
from pathlib import Path
import pandas as pd

# ==============================
# 1. 设置项目路径
# ==============================

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "原始数据"

# 需要检查的数据文件
FILES = [
    "application_train.csv",
    "application_test.csv",
    "bureau.csv",
    "bureau_balance.csv",
    "previous_application.csv",
    "POS_CASH_balance.csv",
    "credit_card_balance.csv",
    "installments_payments.csv",
    "HomeCredit_columns_description.csv",
    "sample_submission.csv"
]


# ==============================
# 2. 检查文件是否存在
# ==============================

print("=" * 60)
print("第一部分：CSV文件完整性检查")
print("=" * 60)

for filename in FILES:
    file_path = DATA_DIR / filename

    if file_path.exists():
        size = file_path.stat().st_size / 1024 / 1024
        print(f"[存在] {filename} | {size:.2f} MB")
    else:
        print(f"[缺失] {filename}")


# ==============================
# 3. 检查每张表的数据规模
# ==============================

print("\n" + "=" * 60)
print("第二部分：数据规模检查")
print("=" * 60)

for filename in FILES:
    file_path = DATA_DIR / filename

    if not file_path.exists():
        continue

    try:
        if filename == "HomeCredit_columns_description.csv":
            df = pd.read_csv(
                file_path,
                encoding="cp1252",
                nrows=5
            )
        else:
            df = pd.read_csv(file_path, nrows=5)

        # 只读取表头和前5行用于初步检查
        header = len(df.columns)

        # 获取完整行数，不将整个文件加载到内存
        with open(file_path, "rb") as f:
            line_count = sum(1 for _ in f) - 1

        print(f"\n文件：{filename}")
        print(f"行数：{line_count}")
        print(f"列数：{header}")

    except Exception as e:
        print(f"读取失败：{filename}")
        print("错误信息：", e)


# ==============================
# 4. 重点检查训练集
# ==============================

print("\n" + "=" * 60)
print("第三部分：训练集详细检查")
print("=" * 60)

train_path = DATA_DIR / "application_train.csv"

train_df = pd.read_csv(train_path)

print("\n训练集前5行：")
print(train_df.head())

print("\n训练集维度：")
print(train_df.shape)

print("\n字段数据类型：")
print(train_df.dtypes)

print("\n缺失值最多的20个字段：")
missing = train_df.isnull().sum().sort_values(
    ascending=False
).head(20)

print(missing)

print("\n目标变量分布：")
print(train_df["TARGET"].value_counts())

print("\n目标变量比例：")
print(train_df["TARGET"].value_counts(normalize=True))


# ==============================
# 5. 检查测试集
# ==============================

print("\n" + "=" * 60)
print("第四部分：测试集检查")
print("=" * 60)

test_path = DATA_DIR / "application_test.csv"

test_df = pd.read_csv(test_path)

print("测试集维度：", test_df.shape)

print("\n测试集前5行：")
print(test_df.head())

print("\n训练集和测试集字段是否一致：")

train_columns = set(train_df.columns)
test_columns = set(test_df.columns)

print("训练集独有字段：", train_columns - test_columns)
print("测试集独有字段：", test_columns - train_columns)

print("\n数据检查完成！")
