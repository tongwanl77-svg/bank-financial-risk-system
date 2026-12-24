
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

# ==================================
# 1. 路径设置
# ==================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "processed"

# 原始全量数据
full_data_path = DATA_DIR / "application_train_fe.csv"
full_X_path = DATA_DIR / "X_valid_scaled.csv"
full_y_path = DATA_DIR / "y_valid.csv"

# 演示数据输出路径
demo_data_path = DATA_DIR / "application_train_fe_demo.csv"
demo_X_path = DATA_DIR / "X_valid_scaled_demo.csv"
demo_y_path = DATA_DIR / "y_valid_demo.csv"

SAMPLE_SIZE = 5000
RANDOM_STATE = 42

# ==================================
# 2. 检查全量文件
# ==================================

for path in [full_data_path, full_X_path, full_y_path]:
    if not path.exists():
        raise FileNotFoundError(f"找不到文件：{path}")

print("正在读取全量数据...")

df = pd.read_csv(full_data_path)
X_valid = pd.read_csv(full_X_path)
y_valid = pd.read_csv(full_y_path).squeeze()

if not isinstance(y_valid, pd.Series):
    raise ValueError("y_valid 不是单列标签数据，请检查文件结构")

if len(X_valid) != len(y_valid):
    raise ValueError("X_valid 和 y_valid 行数不一致")

# ==================================
# 3. 抽取客户画像演示数据
# ==================================

if len(df) < SAMPLE_SIZE:
    raise ValueError("全量客户数据不足 5000 行")

demo_df = df.sample(
    n=SAMPLE_SIZE,
    random_state=RANDOM_STATE
).reset_index(drop=True)

demo_df.to_csv(demo_data_path, index=False)

# ==================================
# 4. 分层抽取模型验证数据
# ==================================

if len(X_valid) < SAMPLE_SIZE:
    raise ValueError("验证集不足 5000 行")

indices = np.arange(len(y_valid))

demo_indices, _ = train_test_split(
    indices,
    train_size=SAMPLE_SIZE,
    stratify=y_valid,
    random_state=RANDOM_STATE
)

demo_X = X_valid.iloc[demo_indices].reset_index(drop=True)
demo_y = y_valid.iloc[demo_indices].reset_index(drop=True)

demo_X.to_csv(demo_X_path, index=False)
demo_y.to_frame(name="TARGET").to_csv(demo_y_path, index=False)

# ==================================
# 5. 输出检查结果
# ==================================

print("\n演示数据生成完成！")
print(f"客户画像数据：{demo_df.shape}")
print(f"验证集特征：{demo_X.shape}")
print(f"验证集标签：{demo_y.shape}")

print("\n演示验证集标签分布：")
print(demo_y.value_counts(normalize=True))

print("\n生成文件：")
print(demo_data_path)
print(demo_X_path)
print(demo_y_path)
