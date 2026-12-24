
# 银行金融风控与客户分析系统

基于机器学习的银行客户信用风险分析与预测系统。项目使用 Home Credit Default Risk 数据集，完成数据处理、特征工程、模型训练、模型评估及 Streamlit 可视化应用。

## 一、项目功能

系统包含五个主要模块：

1. **项目总览**：展示项目背景、数据集信息、技术栈和系统介绍。
2. **客户风险分析**：分析不同年龄、收入、教育程度和职业群体的风险分布。
3. **模型评估**：展示模型性能对比、ROC 曲线、阈值分析、混淆矩阵及特征重要性。
4. **单客户风险预测**：输入客户特征，预测潜在还款困难风险。
5. **批量客户风险预测**：上传 CSV 文件，批量预测客户风险并导出结果。

## 二、技术栈

- Python
- Pandas、NumPy
- Scikit-learn
- Matplotlib、Seaborn
- Plotly
- Streamlit
- Joblib

## 三、项目结构

```text
项目根目录/
├── data/
│   └── processed/       # 演示数据及分析结果
├── models/               # 模型与预处理器
├── reports/              # 数据分析图表
├── src/                  # 项目源码
├── .streamlit/           # Streamlit 配置
├── create_demo_data.py   # 演示数据生成脚本
├── requirements.txt
└── README.md
```

## 四、运行方法

### 1. 克隆项目

```bash
git clone https://github.com/tongwanl77-svg/bank-financial-risk-system.git
cd bank-financial-risk-system
```

### 2. 创建虚拟环境

```bash
python -m venv .venv
```

Windows 激活环境：

```bash
.venv\Scripts\activate
```

### 3. 安装依赖

```bash
pip install -r requirements.txt
```

### 4. 启动系统

```bash
streamlit run src/app.py
```

## 五、演示数据

为方便项目运行，仓库提供小型演示数据：

- `application_train_fe_demo.csv`
- `X_valid_scaled_demo.csv`
- `y_valid_demo.csv`

程序优先读取本地完整数据；完整数据不存在时，自动使用演示数据。

完整数据集未包含在 GitHub 仓库中。

## 六、模型说明

项目尝试了逻辑回归、决策树和随机森林等模型，并进行了模型调参、概率校准及公平性分析。

系统使用的预测模型为去除性别特征后的随机森林模型，并配套保存了所需的数据预处理器。

## 七、注意事项

- 本项目仅用于学习、研究和作品展示。
- 模型预测结果不构成真实金融授信或贷款审批建议。
- 风险阈值仅用于演示分析，不代表实际银行业务决策标准。
- 删除性别特征不意味着完全消除了模型偏差，其他特征仍可能存在代理效应。

## 八、数据来源

Home Credit Default Risk 数据集，来源于 Kaggle 公开竞赛。
