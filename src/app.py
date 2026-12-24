
import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path
import joblib
from batch_predict import predict_batch
# ==================================
# 1. 页面设置
# ==================================

st.set_page_config(
    page_title="银行金融风控与客户分析系统",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models"

# 全量数据和演示数据路径
FULL_DATA_PATH = DATA_DIR / "application_train_fe.csv"
DEMO_DATA_PATH = DATA_DIR / "application_train_fe_demo.csv"

# 优先使用全量数据；不存在时使用演示数据
DATA_PATH = FULL_DATA_PATH if FULL_DATA_PATH.exists() else DEMO_DATA_PATH


# ==================================
# 2. 加载数据
# ==================================

@st.cache_data
def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            "未找到数据文件，请检查 data/processed 目录"
        )

    return pd.read_csv(DATA_PATH)


try:
    df = load_data()
except Exception as e:
    st.error(f"数据读取失败：{e}")
    st.stop()


# ==================================
# 3. 侧边栏导航
# ==================================

# ==================================
# 侧边栏导航
# ==================================

st.sidebar.markdown("""
<div style="padding: 15px 5px 20px 5px;">
    <div style="font-size: 38px;">🏦</div>
    <div style="font-size: 22px; font-weight: 700; color: #2563EB;">
        金融风控系统
    </div>
    <div style="font-size: 12px; color: #64748B; margin-top: 5px;">
        HOME CREDIT DEFAULT RISK
    </div>
</div>
""", unsafe_allow_html=True)

st.sidebar.divider()

st.sidebar.markdown("#### 📌 功能导航")

page = st.sidebar.radio(
    "选择功能页面",
    [
        "项目总览",
        "客户风险分析",
        "模型评估",
        "单客户风险预测",
        "批量客户风险预测"
    ],
    label_visibility="collapsed"
)

st.sidebar.divider()

st.sidebar.markdown("""
<div style="font-size: 12px; color: #64748B; line-height: 1.8;">
    <b>项目类型</b><br>
    数据分析与机器学习<br>
    <b>核心技术</b><br>
    Python · Pandas · Scikit-learn · Streamlit<br>
    <b>数据来源</b><br>
    Home Credit Default Risk
</div>
""", unsafe_allow_html=True)


# ==================================
# 4. 项目总览
# ==================================


if page == "项目总览":

    st.title("🏦 银行金融风控与客户分析系统")
    st.caption("Banking Credit Risk & Customer Analytics Platform")

    st.markdown("""
    基于 Home Credit Default Risk 公开数据集，
    通过数据分析与机器学习方法识别潜在违约风险，
    并提供客户风险画像、模型评估和客户预测功能。
    """)

    st.divider()

    # 核心指标
    st.subheader("📊 数据集概览")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("客户总数", "307,511")

    with col2:
        st.metric("正常还款客户", "282,686")

    with col3:
        st.metric("还款困难客户", "24,825")

    with col4:
        st.metric("整体风险占比", "8.07%")

    st.divider()

    # 项目功能
    st.subheader("🧩 系统功能")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        #### 👥 客户风险分析

        - 年龄与收入风险分析
        - 教育程度与职业风险分析
        - 不同贷款类型风险对比

        #### 🤖 机器学习模型

        - 逻辑回归
        - 决策树
        - 随机森林
        - 模型调参与概率校准
        """)

    with col2:
        st.markdown("""
        #### 🔍 客户风险预测

        - 单客户风险预测
        - 批量客户风险预测
        - 客户风险等级划分
        - 风险预警名单导出

        #### 📈 模型评估

        - ROC-AUC 指标
        - 混淆矩阵
        - ROC 曲线
        - 特征重要性分析
        """)

    st.divider()

    # 技术栈
    st.subheader("🛠️ 项目技术栈")

    tech1, tech2, tech3, tech4, tech5 = st.columns(5)

    tech1.info("Python\n数据处理")
    tech2.info("Pandas\n数据分析")
    tech3.info("Scikit-learn\n机器学习")
    tech4.info("Plotly\n数据可视化")
    tech5.info("Streamlit\n交互式应用")

    st.divider()

    # 项目说明
    st.subheader("📌 项目说明")

    st.markdown("""
    - **数据来源：** Home Credit Default Risk 公开数据集。
    - **项目目标：** 探索客户特征与还款困难之间的关系，构建风险预测模型。
    - **应用场景：** 教学研究、数据分析与机器学习项目展示。
    - **注意事项：** 本项目为公开数据集上的分析原型，不构成真实授信决策依据。
    """)



# ==================================
# 5. 其他页面暂时保留
# ==================================



elif page == "客户风险分析":

    st.title("👥 客户风险分析")
    st.caption("Customer Risk Profiling | 多维度客户还款困难特征分析")

    st.divider()

    # 统一图表样式
    chart_config = {
        "template": "plotly_white",
        "font": dict(family="Arial", size=13, color="#334155"),
        "title_font": dict(size=17, color="#1E293B"),
        "margin": dict(l=20, r=20, t=60, b=30),
        "height": 380
    }

    # ==================================
    # 1. 整体风险概览
    # ==================================

    total_customers = len(df)
    risk_customers = int(df["TARGET"].sum())
    overall_risk = df["TARGET"].mean() * 100

    col1, col2, col3 = st.columns(3)

    col1.metric("客户总数", f"{total_customers:,}")
    col2.metric("历史还款困难客户", f"{risk_customers:,}")
    col3.metric("整体还款困难率", f"{overall_risk:.2f}%")

    st.divider()

    # ==================================
    # 2. 年龄与收入风险分析
    # ==================================

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("一、年龄维度风险分析")

        age_df = df.copy()
        age_df["客户年龄"] = -age_df["DAYS_BIRTH"] / 365.25

        age_df["年龄分组"] = pd.cut(
            age_df["客户年龄"],
            bins=[20, 30, 40, 50, 60, 70],
            labels=["20-30岁", "30-40岁", "40-50岁", "50-60岁", "60-70岁"],
            include_lowest=True
        )

        age_risk = (
            age_df.groupby("年龄分组", observed=False)["TARGET"]
            .agg(["count", "mean"])
            .reset_index()
        )

        age_risk["风险率"] = age_risk["mean"] * 100

        fig_age = px.bar(
            age_risk,
            x="年龄分组",
            y="风险率",
            text=age_risk["风险率"].round(2).astype(str) + "%",
            color="风险率",
            color_continuous_scale="Blues",
            hover_data={"count": True, "风险率": ":.2f"},
            labels={
                "年龄分组": "客户年龄",
                "风险率": "还款困难率（%）",
                "count": "客户数量"
            }
        )

        fig_age.update_layout(**chart_config, coloraxis_showscale=False)
        fig_age.update_traces(textposition="outside")

        st.plotly_chart(fig_age, use_container_width=True)

        st.caption("年轻客户群体的历史还款困难率相对较高。")

    with col2:

        st.subheader("二、收入维度风险分析")

        income_df = df.copy()

        income_df["收入分组"] = pd.qcut(
            income_df["AMT_INCOME_TOTAL"],
            q=5,
            labels=["低收入", "中低收入", "中等收入", "中高收入", "高收入"],
            duplicates="drop"
        )

        income_risk = (
            income_df.groupby("收入分组", observed=False)["TARGET"]
            .agg(["count", "mean"])
            .reset_index()
        )

        income_risk["风险率"] = income_risk["mean"] * 100

        fig_income = px.bar(
            income_risk,
            x="收入分组",
            y="风险率",
            text=income_risk["风险率"].round(2).astype(str) + "%",
            color="风险率",
            color_continuous_scale="Blues",
            hover_data={"count": True, "风险率": ":.2f"},
            labels={
                "收入分组": "客户收入水平",
                "风险率": "还款困难率（%）",
                "count": "客户数量"
            }
        )

        fig_income.update_layout(**chart_config, coloraxis_showscale=False)
        fig_income.update_traces(textposition="outside")

        st.plotly_chart(fig_income, use_container_width=True)

        st.caption("不同收入群体的风险率存在差异，但并非严格单调关系。")

    st.divider()

    # ==================================
    # 3. 教育与职业风险分析
    # ==================================

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("三、教育程度风险分析")

        education_risk = (
            df.groupby("NAME_EDUCATION_TYPE")["TARGET"]
            .agg(["count", "mean"])
            .reset_index()
        )

        education_risk["风险率"] = education_risk["mean"] * 100

        education_risk = education_risk.sort_values(
            "风险率", ascending=False
        )

        fig_education = px.bar(
            education_risk,
            x="NAME_EDUCATION_TYPE",
            y="风险率",
            text=education_risk["风险率"].round(2).astype(str) + "%",
            color="风险率",
            color_continuous_scale="Blues",
            hover_data={"count": True, "风险率": ":.2f"},
            labels={
                "NAME_EDUCATION_TYPE": "教育程度",
                "风险率": "还款困难率（%）",
                "count": "客户数量"
            }
        )

        fig_education.update_layout(
            **chart_config,
            coloraxis_showscale=False,
            xaxis_tickangle=-25
        )

        fig_education.update_traces(textposition="outside")

        st.plotly_chart(fig_education, use_container_width=True)

    with col2:

        st.subheader("四、职业类型风险分析")

        occupation_risk = (
            df.groupby("OCCUPATION_TYPE")["TARGET"]
            .agg(["count", "mean"])
            .reset_index()
        )

        occupation_risk["风险率"] = occupation_risk["mean"] * 100

        occupation_risk = occupation_risk.sort_values(
            "风险率", ascending=True
        )

        fig_occupation = px.bar(
            occupation_risk,
            x="风险率",
            y="OCCUPATION_TYPE",
            orientation="h",
            text=occupation_risk["风险率"].round(2).astype(str) + "%",
            color="风险率",
            color_continuous_scale="Blues",
            hover_data={"count": True, "风险率": ":.2f"},
            labels={
                "OCCUPATION_TYPE": "职业类型",
                "风险率": "还款困难率（%）",
                "count": "客户数量"
            }
        )

        fig_occupation.update_layout(
            **{**chart_config, "height": 520},
            coloraxis_showscale=False
        )

        fig_occupation.update_traces(textposition="outside")

        st.plotly_chart(fig_occupation, use_container_width=True)

    st.divider()

    # ==================================
    # 4. 风险分析总结
    # ==================================

    st.subheader("📋 客户风险分析总结")

    summary_col1, summary_col2 = st.columns(2)

    with summary_col1:
        st.info("""
        **年龄与收入特征**

        - 年轻客户群体的历史还款困难率相对较高。
        - 不同收入群体存在风险差异。
        - 收入与风险之间并非简单的线性关系。
        """)

    with summary_col2:
        st.info("""
        **教育与职业特征**

        - 不同教育程度客户的风险率存在差异。
        - 部分职业群体的历史风险率较高。
        - 职业类别样本量不同，需要结合客户数量分析。
        """)

    st.warning("""
    **分析说明：** 本页面展示的是公开历史数据中的描述性统计结果。
    风险率不代表因果关系，也不能直接作为个人授信决策依据。
    """)




elif page == "模型评估":

    import numpy as np
    import joblib

    from sklearn.metrics import (
        roc_curve,
        roc_auc_score,
        confusion_matrix,
        brier_score_loss
    )

    st.title("📈 模型评估中心")
    st.caption("Model Evaluation | 模型性能、分类效果与概率校准")

    st.divider()

    # ==================================
    # 1. 加载模型与验证集
    # ==================================

    @st.cache_resource
    def load_model():
        return joblib.load(
            BASE_DIR / "models" / "random_forest_no_gender.pkl"
        )


    @st.cache_data
    def load_validation_data():

        full_X_path = DATA_DIR / "X_valid_scaled.csv"
        full_y_path = DATA_DIR / "y_valid.csv"

        demo_X_path = DATA_DIR / "X_valid_scaled_demo.csv"
        demo_y_path = DATA_DIR / "y_valid_demo.csv"

        # 优先使用全量验证集
        if full_X_path.exists() and full_y_path.exists():
            X_path = full_X_path
            y_path = full_y_path

        # 全量数据不存在时使用演示验证集
        elif demo_X_path.exists() and demo_y_path.exists():
            X_path = demo_X_path
            y_path = demo_y_path

        else:
            raise FileNotFoundError(
                "未找到验证集，请检查 data/processed 目录"
            )

        X_valid = pd.read_csv(X_path)
        y_valid = pd.read_csv(y_path).squeeze()

        if len(X_valid) != len(y_valid):
            raise ValueError("验证集特征和标签的行数不一致")

        return X_valid, y_valid

    try:
        model = load_model()
        X_valid, y_valid = load_validation_data()

        feature_columns = joblib.load(
            BASE_DIR / "models" / "no_gender_feature_columns.pkl"
        )

        X_valid = X_valid.reindex(
            columns=feature_columns,
            fill_value=0
        )

        probabilities = model.predict_proba(X_valid)[:, 1]

    except Exception as e:
        st.error(f"模型或验证集加载失败：{e}")
        st.stop()

    # ==================================
    # 2. 模型性能对比
    # ==================================

    st.subheader("一、三种机器学习模型性能对比")

    comparison = pd.DataFrame({
        "模型": ["逻辑回归", "决策树", "随机森林"],
        "Accuracy": [0.6877, 0.6533, 0.7325],
        "Precision": [0.1609, 0.1452, 0.1688],
        "Recall": [0.6806, 0.6741, 0.5893],
        "F1": [0.2603, 0.2389, 0.2624],
        "ROC-AUC": [0.7501, 0.7170, 0.7354]
    })

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("逻辑回归 AUC", "0.7501")
    col2.metric("决策树 AUC", "0.7170")
    col3.metric("随机森林 AUC", "0.7354")
    col4.metric("随机森林 F1", "0.2624")

    st.dataframe(
        comparison.style.format({
            "Accuracy": "{:.4f}",
            "Precision": "{:.4f}",
            "Recall": "{:.4f}",
            "F1": "{:.4f}",
            "ROC-AUC": "{:.4f}"
        }),
        use_container_width=True,
        hide_index=True
    )

    comparison_melt = comparison.melt(
        id_vars="模型",
        var_name="评价指标",
        value_name="得分"
    )

    fig_compare = px.bar(
        comparison_melt,
        x="评价指标",
        y="得分",
        color="模型",
        barmode="group",
        text_auto=".3f",
        title="不同模型评价指标对比",
        template="plotly_white"
    )

    fig_compare.update_layout(
        height=420,
        margin=dict(l=20, r=20, t=60, b=30),
        yaxis_range=[0, 1]
    )

    st.plotly_chart(fig_compare, use_container_width=True)

    st.info(
        "逻辑回归 ROC-AUC 最高；随机森林 Accuracy 和 F1 略高。"
        "不同模型的比较结果来自原有验证实验，"
        "当前页面使用删除性别特征后的校准随机森林进行预测展示。"
    )

    st.divider()

    # ==================================
    # 3. 当前模型指标
    # ==================================

    st.subheader("二、当前随机森林模型表现")

    current_auc = roc_auc_score(y_valid, probabilities)
    current_brier = brier_score_loss(y_valid, probabilities)

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("ROC-AUC", f"{current_auc:.4f}")
    c2.metric("Brier Score", f"{current_brier:.4f}")
    c3.metric("验证集客户数", f"{len(y_valid):,}")
    c4.metric("输入特征数量", f"{X_valid.shape[1]}")

    st.caption(
        "ROC-AUC 越高通常代表区分能力越强；"
        "Brier Score 越低通常代表概率预测误差越小。"
    )

    st.divider()

    # ==================================
    # 4. ROC曲线
    # ==================================

    st.subheader("三、ROC 曲线分析")

    fpr, tpr, thresholds = roc_curve(
        y_valid,
        probabilities
    )

    roc_df = pd.DataFrame({
        "假正率": fpr,
        "真正率": tpr
    })

    fig_roc = px.line(
        roc_df,
        x="假正率",
        y="真正率",
        title=f"随机森林 ROC 曲线（AUC={current_auc:.4f}）",
        template="plotly_white"
    )

    fig_roc.add_shape(
        type="line",
        x0=0, y0=0,
        x1=1, y1=1,
        line=dict(dash="dash", color="gray")
    )

    fig_roc.update_layout(
        height=420,
        margin=dict(l=20, r=20, t=60, b=30)
    )

    st.plotly_chart(fig_roc, use_container_width=True)

    st.divider()

    # ==================================
    # 5. 混淆矩阵与阈值分析
    # ==================================

    st.subheader("四、分类阈值与混淆矩阵")

    threshold = st.slider(
        "调整分类阈值",
        min_value=0.01,
        max_value=0.50,
        value=0.10,
        step=0.01,
        key="model_threshold"
    )

    predictions = (
        probabilities >= threshold
    ).astype(int)

    cm = confusion_matrix(
        y_valid,
        predictions,
        labels=[0, 1]
    )

    cm_df = pd.DataFrame(
        cm,
        index=["实际正常", "实际还款困难"],
        columns=["预测正常", "预测还款困难"]
    )

    left, right = st.columns([1.2, 1])

    with left:

        fig_cm = px.imshow(
            cm_df,
            text_auto=True,
            color_continuous_scale="Blues",
            title=f"混淆矩阵（阈值={threshold:.2f}）",
            labels={
                "x": "预测类别",
                "y": "实际类别",
                "color": "客户数量"
            },
            template="plotly_white"
        )

        fig_cm.update_layout(height=420)

        st.plotly_chart(fig_cm, use_container_width=True)

    tn, fp, fn, tp = cm.ravel()

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    with right:

        st.markdown("#### 当前阈值评价指标")

        st.metric("Precision", f"{precision:.2%}")
        st.metric("Recall", f"{recall:.2%}")
        st.metric("F1 Score", f"{f1:.4f}")

        st.metric("预测高风险客户数", f"{tp + fp:,}")
        st.metric("漏判风险客户数", f"{fn:,}")

        st.caption(
            "降低阈值通常会增加识别出的风险客户数量，"
            "但也可能增加误报。"
        )

    st.divider()

    # ==================================
    # 6. 特征重要性
    # ==================================

    st.subheader("五、随机森林特征重要性")

    importance_model = None

    if hasattr(model, "calibrated_classifiers_"):

        calibrated = model.calibrated_classifiers_[0]

        if hasattr(calibrated, "estimator"):
            importance_model = calibrated.estimator

        elif hasattr(calibrated, "base_estimator"):
            importance_model = calibrated.base_estimator

    elif hasattr(model, "feature_importances_"):
        importance_model = model

    if (
        importance_model is not None
        and hasattr(importance_model, "feature_importances_")
    ):

        importance_df = pd.DataFrame({
            "特征": feature_columns,
            "重要性": importance_model.feature_importances_
        })

        importance_df = importance_df.sort_values(
            "重要性",
            ascending=False
        ).head(15)

        fig_importance = px.bar(
            importance_df.sort_values("重要性"),
            x="重要性",
            y="特征",
            orientation="h",
            color="重要性",
            color_continuous_scale="Blues",
            title="随机森林 Top 15 特征重要性",
            template="plotly_white"
        )

        fig_importance.update_layout(
            height=550,
            coloraxis_showscale=False,
            margin=dict(l=20, r=20, t=60, b=30)
        )

        st.plotly_chart(
            fig_importance,
            use_container_width=True
        )

    else:

        st.warning(
            "当前校准模型未直接暴露随机森林特征重要性，"
            "暂不展示该图。"
        )

    st.divider()

    # ==================================
    # 7. 概率校准
    # ==================================

    st.subheader("六、预测概率校准分析")

    calibration_df = pd.DataFrame({
        "预测概率": probabilities,
        "实际标签": np.asarray(y_valid)
    })

    calibration_df["风险分组"] = pd.qcut(
        calibration_df["预测概率"].rank(method="first"),
        q=10,
        labels=False
    )

    calibration_result = (
        calibration_df.groupby("风险分组")
        .agg(
            平均预测概率=("预测概率", "mean"),
            实际还款困难率=("实际标签", "mean")
        )
        .reset_index()
    )

    calibration_result["平均预测概率"] *= 100
    calibration_result["实际还款困难率"] *= 100

    fig_calibration = px.line(
        calibration_result,
        x="平均预测概率",
        y="实际还款困难率",
        markers=True,
        title="预测概率与实际还款困难率对比",
        template="plotly_white",
        labels={
            "平均预测概率": "平均预测概率（%）",
            "实际还款困难率": "实际还款困难率（%）"
        }
    )

    fig_calibration.add_shape(
        type="line",
        x0=0, y0=0,
        x1=100, y1=100,
        line=dict(dash="dash", color="gray")
    )

    fig_calibration.update_layout(
        height=420,
        margin=dict(l=20, r=20, t=60, b=30)
    )

    st.plotly_chart(
        fig_calibration,
        use_container_width=True
    )

    st.caption(
        "将客户按预测概率划分为十组，比较每组平均预测概率与实际还款困难率。"
        "越接近对角线，说明分组层面的概率校准效果越好。"
    )

    st.warning(
        "本项目模型用于公开数据集上的实验分析。"
        "分类阈值仅供交互演示，不代表真实银行授信或风险预警标准。"
    )




elif page == "单客户风险预测":

    import numpy as np
    import joblib

    st.title("🔍 单客户风险预测")
    st.caption("Individual Credit Risk Assessment | 单客户还款困难风险评估")

    st.divider()

    # ==================================
    # 1. 加载模型与预处理器
    # ==================================

    @st.cache_resource
    def load_prediction_assets():

        assets = {
            "numeric_imputer": joblib.load(
                BASE_DIR / "models" / "numeric_imputer.pkl"
            ),
            "category_imputer": joblib.load(
                BASE_DIR / "models" / "category_imputer.pkl"
            ),
            "encoder": joblib.load(
                BASE_DIR / "models" / "encoder.pkl"
            ),
            "scaler": joblib.load(
                BASE_DIR / "models" / "scaler.pkl"
            ),
            "info": joblib.load(
                BASE_DIR / "models" / "preprocessing_info.pkl"
            ),
            "scale_columns": joblib.load(
                BASE_DIR / "models" / "scale_columns.pkl"
            ),
            "feature_columns": joblib.load(
                BASE_DIR / "models" / "no_gender_feature_columns.pkl"
            ),
            "model": joblib.load(
                BASE_DIR / "models" / "random_forest_no_gender.pkl"
            )
        }

        return assets

    try:
        assets = load_prediction_assets()

    except Exception as e:
        st.error(f"模型加载失败：{e}")
        st.stop()

    # ==================================
    # 2. 客户信息录入
    # ==================================

    st.subheader("一、客户基本信息")

    st.info(
        "请填写客户基本信息。带有默认值的其他特征仅用于演示模型调用流程。"
    )

    with st.form("customer_form"):

        st.markdown("#### 💰 经济与贷款信息")

        col1, col2 = st.columns(2)

        with col1:

            income = st.number_input(
                "年收入（元）",
                min_value=10000,
                max_value=10000000,
                value=150000,
                step=10000
            )

            credit = st.number_input(
                "贷款金额（元）",
                min_value=10000,
                max_value=5000000,
                value=500000,
                step=10000
            )

        with col2:

            annuity = st.number_input(
                "贷款年金（元）",
                min_value=1000,
                max_value=1000000,
                value=25000,
                step=1000
            )

            contract_type = st.selectbox(
                "贷款类型",
                [
                    "Cash loans",
                    "Revolving loans"
                ]
            )

        st.divider()

        st.markdown("#### 👤 客户个人信息")

        col1, col2 = st.columns(2)

        with col1:

            age = st.number_input(
                "客户年龄",
                min_value=20,
                max_value=70,
                value=35
            )

            employment_years = st.number_input(
                "工作年限",
                min_value=0.0,
                max_value=50.0,
                value=5.0,
                step=0.5
            )

        with col2:

            education = st.selectbox(
                "教育程度",
                [
                    "Secondary / secondary special",
                    "Higher education",
                    "Incomplete higher",
                    "Lower secondary",
                    "Academic degree"
                ]
            )

            income_type = st.selectbox(
                "收入来源",
                [
                    "Working",
                    "Commercial associate",
                    "State servant",
                    "Pensioner",
                    "Unemployed",
                    "Student"
                ]
            )

        submitted = st.form_submit_button(
            "🔍 开始风险预测",
            use_container_width=True
        )

    # ==================================
    # 3. 执行预测
    # ==================================

    if submitted:

        try:

            with st.spinner("正在进行客户特征处理与风险预测..."):

                raw_data = pd.read_csv(
                    DATA_PATH,
                    nrows=1
                )

                customer = raw_data.drop(
                    columns=["TARGET", "SK_ID_CURR"],
                    errors="ignore"
                ).copy()

                # 覆盖用户输入
                customer["DAYS_BIRTH"] = -age * 365.25
                customer["AMT_INCOME_TOTAL"] = income
                customer["AMT_CREDIT"] = credit
                customer["AMT_ANNUITY"] = annuity
                customer["DAYS_EMPLOYED"] = -employment_years * 365
                customer["NAME_EDUCATION_TYPE"] = education
                customer["NAME_INCOME_TYPE"] = income_type
                customer["NAME_CONTRACT_TYPE"] = contract_type

                # 特征工程
                customer["DAYS_EMPLOYED_ANOMALY"] = 0

                customer["INCOME_LOG"] = np.log1p(
                    max(income, 0)
                )

                customer["CHILDREN_ANOMALY"] = 0
                customer["FAMILY_SIZE_ANOMALY"] = 0

                anomaly_thresholds = {
                    "OBS_30": 17,
                    "DEF_30": 4,
                    "OBS_60": 16,
                    "DEF_60": 3
                }

                for col, threshold_value in anomaly_thresholds.items():

                    if col in customer.columns:

                        customer[col + "_ANOMALY"] = (
                            customer[col] > threshold_value
                        ).astype(int)

                    else:

                        customer[col + "_ANOMALY"] = 0

                # 原始特征对齐
                raw_columns = assets["info"]["raw_feature_columns"]

                customer = customer.reindex(
                    columns=raw_columns
                )

                # 缺失标记
                for col in assets["info"]["missing_columns"]:

                    customer[col + "_MISSING"] = (
                        customer[col].isnull().astype(int)
                    )

                # 数值型与类别型缺失值填补
                numeric_columns = assets["info"]["numeric_columns"]
                category_columns = assets["info"]["category_columns"]

                customer[numeric_columns] = (
                    assets["numeric_imputer"].transform(
                        customer[numeric_columns]
                    )
                )

                customer[category_columns] = (
                    assets["category_imputer"].transform(
                        customer[category_columns]
                    )
                )

                # 独热编码
                encoded = assets["encoder"].transform(
                    customer[category_columns]
                )

                encoded_df = pd.DataFrame(
                    encoded,
                    columns=assets["encoder"].get_feature_names_out(
                        category_columns
                    ),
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
                customer[assets["scale_columns"]] = (
                    assets["scaler"].transform(
                        customer[assets["scale_columns"]]
                    )
                )

                # 删除性别特征
                customer = customer.drop(
                    columns=[
                        col for col in customer.columns
                        if col.startswith("CODE_GENDER_")
                    ],
                    errors="ignore"
                )

                # 模型特征对齐
                customer = customer.reindex(
                    columns=assets["feature_columns"],
                    fill_value=0
                )

                # 模型预测
                probability = assets["model"].predict_proba(
                    customer
                )[0, 1]

            # ==================================
            # 4. 风险等级判断
            # ==================================

            if probability < 0.05:

                risk_level = "低风险"
                risk_color = "success"

            elif probability < 0.10:

                risk_level = "较低风险"
                risk_color = "success"

            elif probability < 0.15:

                risk_level = "中风险"
                risk_color = "warning"

            elif probability < 0.20:

                risk_level = "较高风险"
                risk_color = "warning"

            else:

                risk_level = "高风险"
                risk_color = "error"

            # ==================================
            # 5. 预测结果展示
            # ==================================

            st.divider()

            st.subheader("二、客户风险评估结果")

            result_col1, result_col2 = st.columns(2)

            with result_col1:

                st.metric(
                    "预测还款困难概率",
                    f"{probability:.2%}"
                )

            with result_col2:

                st.metric(
                    "客户风险等级",
                    risk_level
                )

            st.markdown("#### 风险概率可视化")

            st.progress(
                float(probability)
            )

            st.caption(
                f"模型预测概率：{probability:.2%}"
            )

            if risk_color == "success":

                st.success(
                    f"当前预测结果：{risk_level}"
                )

            elif risk_color == "warning":

                st.warning(
                    f"当前预测结果：{risk_level}"
                )

            else:

                st.error(
                    f"当前预测结果：{risk_level}"
                )

            # ==================================
            # 6. 客户信息摘要
            # ==================================

            st.divider()

            st.subheader("三、客户信息摘要")

            info1, info2, info3, info4 = st.columns(4)

            info1.metric("客户年龄", f"{age} 岁")
            info2.metric("年收入", f"{income:,} 元")
            info3.metric("贷款金额", f"{credit:,} 元")
            info4.metric("工作年限", f"{employment_years} 年")

            st.divider()

            st.subheader("四、模型分析说明")

            st.markdown(f"""
            - **模型类型：** 删除性别特征后的校准随机森林。
            - **模型输入特征：** {customer.shape[1]} 个。
            - **预测概率：** {probability:.2%}。
            - **风险等级：** {risk_level}。
            - **贷款类型：** {contract_type}。
            """)

            st.warning(
                "本页面为公开数据集上的交互式演示原型。"
                "未填写的客户特征沿用数据集首条记录，因此预测结果"
                "不能代表真实客户的完整风险水平，也不能用于真实授信决策。"
            )

        except Exception as e:

            st.error(f"预测过程中发生错误：{e}")





elif page == "批量客户风险预测":

    st.title("📊 批量客户风险预测")
    st.caption("批量风险识别 · 客户画像分析 · 风险名单筛选与导出")

    st.divider()

    # =====================================
    # 1. 初始化会话状态
    # =====================================

    if "batch_results" not in st.session_state:
        st.session_state.batch_results = None

    if "batch_upload_df" not in st.session_state:
        st.session_state.batch_upload_df = None

    if "batch_filename" not in st.session_state:
        st.session_state.batch_filename = None

    # 图表统一样式
    chart_config = {
        "template": "plotly_white",
        "font": {"family": "Arial", "size": 13, "color": "#334155"},
        "title_font": {"size": 17, "color": "#1E293B"},
        "margin": dict(l=30, r=30, t=65, b=35),
        "height": 360
    }

    # =====================================
    # 2. 上传客户数据
    # =====================================

    st.subheader("📁 一、上传客户数据")

    st.markdown("""
    <div style="
        background-color:#EFF6FF;
        padding:15px 18px;
        border-radius:10px;
        border-left:4px solid #2563EB;
        margin-bottom:15px;">
        <span style="color:#1E40AF;font-weight:600;">
            数据上传说明
        </span>
        <div style="color:#475569;font-size:13px;margin-top:6px;">
            请上传与项目特征结构一致的 CSV 文件。
            系统将自动完成数据处理、风险概率预测和客户分层。
        </div>
    </div>
    """, unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "选择客户 CSV 文件",
        type=["csv"],
        help="请上传与 application_train_fe.csv 特征结构一致的数据",
        key="batch_uploader"
    )

    if uploaded_file is not None:

        if st.session_state.batch_filename != uploaded_file.name:
            st.session_state.batch_results = None
            st.session_state.batch_upload_df = None
            st.session_state.batch_filename = uploaded_file.name

        try:
            upload_df = pd.read_csv(uploaded_file)

            st.success("文件读取成功！")

            col1, col2, col3 = st.columns(3)

            col1.metric("客户总数量", f"{len(upload_df):,}")
            col2.metric("数据字段数量", f"{upload_df.shape[1]:,}")
            col3.metric(
                "数据完整性",
                f"{(1 - upload_df.isnull().sum().sum() / max(upload_df.size, 1)):.1%}"
            )

            with st.expander("查看上传数据预览", expanded=False):
                st.dataframe(
                    upload_df.head(10),
                    width="stretch",
                    hide_index=True
                )

            st.divider()

            # =====================================
            # 3. 批量预测设置
            # =====================================

            st.subheader("⚙️ 二、批量预测设置")

            setting_col1, setting_col2 = st.columns([2, 1])

            with setting_col1:
                threshold = st.slider(
                    "风险预警阈值",
                    min_value=0.01,
                    max_value=0.50,
                    value=0.10,
                    step=0.01,
                    key="batch_threshold"
                )

                st.caption(
                    f"当前预警阈值：{threshold:.0%}。"
                    "当客户预测风险概率达到或超过该值时，系统将标记为预警客户。"
                )

            with setting_col2:
                st.markdown(
                    f"""
                    <div style="
                        background:#F8FAFC;
                        border:1px solid #E2E8F0;
                        border-radius:10px;
                        padding:15px;
                        text-align:center;">
                        <div style="font-size:13px;color:#64748B;">
                            当前预警阈值
                        </div>
                        <div style="
                            font-size:30px;
                            font-weight:700;
                            color:#2563EB;
                            margin-top:5px;">
                            {threshold:.0%}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            if st.button(
                "🚀 开始批量风险预测",
                type="primary",
                width="stretch"
            ):

                try:
                    with st.spinner("正在进行批量预测，请稍候..."):

                        new_results = predict_batch(
                            upload_df,
                            threshold=threshold
                        )

                    st.session_state.batch_results = new_results.copy()
                    st.session_state.batch_upload_df = upload_df.copy()

                    st.success("批量预测完成！")

                except Exception as e:
                    st.error(f"批量预测失败：{e}")
                    st.exception(e)

        except Exception as e:
            st.error(f"文件读取失败：{e}")
            st.exception(e)

    # =====================================
    # 4. 读取已保存预测结果
    # =====================================

    if st.session_state.batch_results is not None:

        results = st.session_state.batch_results.copy()
        upload_df = st.session_state.batch_upload_df.copy()

        profile_df = pd.concat(
            [
                upload_df.reset_index(drop=True),
                results.reset_index(drop=True)
            ],
            axis=1
        )

        if "DAYS_BIRTH" in profile_df.columns:
            profile_df["年龄"] = (
                -profile_df["DAYS_BIRTH"] / 365
            ).round(1)

        # =====================================
        # 5. 批量预测结果统计
        # =====================================

        st.divider()
        st.header("📈 三、批量预测结果统计")

        high_risk_count = (
            results["风险等级"] == "高风险"
        ).sum()

        warning_count = (
            results["是否超过预警阈值"] == "是"
        ).sum()

        total_count = len(results)

        warning_rate = (
            warning_count / total_count
            if total_count > 0 else 0
        )

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "预测客户总数",
            f"{total_count:,}"
        )

        col2.metric(
            "高风险客户",
            f"{int(high_risk_count):,}"
        )

        col3.metric(
            "预警客户数量",
            f"{int(warning_count):,}"
        )

        col4.metric(
            "预警客户占比",
            f"{warning_rate:.2%}"
        )

        # 风险等级分布
        st.subheader("风险等级分布")

        risk_order = [
            "低风险",
            "较低风险",
            "中风险",
            "较高风险",
            "高风险"
        ]

        risk_counts = (
            results["风险等级"]
            .value_counts()
            .reindex(risk_order, fill_value=0)
        )

        fig = px.pie(
            names=risk_counts.index,
            values=risk_counts.values,
            title="客户风险等级结构",
            hole=0.48,
            color=risk_counts.index,
            color_discrete_map={
                "低风险": "#22C55E",
                "较低风险": "#86EFAC",
                "中风险": "#FACC15",
                "较高风险": "#FB923C",
                "高风险": "#EF4444"
            }
        )

        fig.update_traces(
            textposition="inside",
            textinfo="percent+label",
            hovertemplate="%{label}<br>客户数量：%{value}<br>占比：%{percent}<extra></extra>"
        )

        fig.update_layout(
            **chart_config,
            showlegend=False
        )

        st.plotly_chart(fig, width="stretch")

        # =====================================
        # 6. 客户预测明细
        # =====================================

        st.subheader("📋 客户预测明细")

        display_results = results.copy()

        display_results["违约风险概率"] = (
            display_results["违约风险概率"] * 100
        ).round(2).astype(str) + "%"

        st.dataframe(
            display_results,
            width="stretch",
            hide_index=True
        )

        # =====================================
        # 7. 高风险客户画像
        # =====================================

        st.divider()
        st.header("👥 四、高风险客户画像分析")

        high_group = profile_df[
            profile_df["风险等级"] == "高风险"
        ]

        low_group = profile_df[
            profile_df["风险等级"] == "低风险"
        ]

        col1, col2, col3 = st.columns(3)

        if "年龄" in profile_df.columns and len(high_group) > 0:
            col1.metric(
                "高风险客户平均年龄",
                f"{high_group['年龄'].mean():.1f} 岁"
            )
        else:
            col1.metric("高风险客户平均年龄", "暂无数据")

        if "AMT_INCOME_TOTAL" in profile_df.columns and len(high_group) > 0:
            col2.metric(
                "高风险客户平均收入",
                f"{high_group['AMT_INCOME_TOTAL'].mean():,.0f}"
            )
        else:
            col2.metric("高风险客户平均收入", "暂无数据")

        if "AMT_CREDIT" in profile_df.columns and len(high_group) > 0:
            col3.metric(
                "高风险客户平均贷款",
                f"{high_group['AMT_CREDIT'].mean():,.0f}"
            )
        else:
            col3.metric("高风险客户平均贷款", "暂无数据")

        # =====================================
        # 8. 高低风险客户对比
        # =====================================

        st.subheader("客户群体特征对比")

        left_chart, right_chart = st.columns(2)

        # 收入对比
        with left_chart:

            if (
                "AMT_INCOME_TOTAL" in profile_df.columns
                and len(high_group) > 0
                and len(low_group) > 0
            ):

                income_compare = pd.DataFrame({
                    "客户群体": ["高风险客户", "低风险客户"],
                    "平均收入": [
                        high_group["AMT_INCOME_TOTAL"].mean(),
                        low_group["AMT_INCOME_TOTAL"].mean()
                    ]
                })

                fig_income = px.bar(
                    income_compare,
                    x="客户群体",
                    y="平均收入",
                    color="客户群体",
                    title="高低风险客户平均收入",
                    color_discrete_map={
                        "高风险客户": "#EF4444",
                        "低风险客户": "#2563EB"
                    },
                    text_auto=",.0f"
                )

                fig_income.update_layout(
                    **chart_config,
                    showlegend=False
                )

                st.plotly_chart(
                    fig_income,
                    width="stretch"
                )

            else:
                st.info("收入对比数据不足。")

        # 贷款金额对比
        with right_chart:

            if (
                "AMT_CREDIT" in profile_df.columns
                and len(high_group) > 0
                and len(low_group) > 0
            ):

                credit_compare = pd.DataFrame({
                    "客户群体": ["高风险客户", "低风险客户"],
                    "平均贷款金额": [
                        high_group["AMT_CREDIT"].mean(),
                        low_group["AMT_CREDIT"].mean()
                    ]
                })

                fig_credit = px.bar(
                    credit_compare,
                    x="客户群体",
                    y="平均贷款金额",
                    color="客户群体",
                    title="高低风险客户平均贷款金额",
                    color_discrete_map={
                        "高风险客户": "#EF4444",
                        "低风险客户": "#2563EB"
                    },
                    text_auto=",.0f"
                )

                fig_credit.update_layout(
                    **chart_config,
                    showlegend=False
                )

                st.plotly_chart(
                    fig_credit,
                    width="stretch"
                )

            else:
                st.info("贷款金额对比数据不足。")

        # 学历分布
        st.subheader("高风险客户学历结构")

        if (
            "NAME_EDUCATION_TYPE" in profile_df.columns
            and len(high_group) > 0
        ):

            education_counts = (
                high_group["NAME_EDUCATION_TYPE"]
                .fillna("未知")
                .value_counts()
                .reset_index()
            )

            education_counts.columns = ["学历", "客户数量"]

            fig_education = px.pie(
                education_counts,
                names="学历",
                values="客户数量",
                title="高风险客户学历分布",
                hole=0.4
            )

            fig_education.update_layout(**chart_config)

            st.plotly_chart(
                fig_education,
                width="stretch"
            )

        else:
            st.info("暂无可用于学历分析的数据。")

        # =====================================
        # 9. 风险客户筛选与导出
        # =====================================

        st.divider()
        st.header("📥 五、风险客户筛选与名单导出")

        filter_col1, filter_col2 = st.columns([1, 2])

        with filter_col1:
            selected_risk = st.selectbox(
                "选择风险等级",
                [
                    "全部",
                    "低风险",
                    "较低风险",
                    "中风险",
                    "较高风险",
                    "高风险"
                ],
                key="risk_filter"
            )

        if selected_risk == "全部":
            filtered_df = profile_df.copy()
        else:
            filtered_df = profile_df[
                profile_df["风险等级"] == selected_risk
            ].copy()

        filtered_df = filtered_df.sort_values(
            by="违约风险概率",
            ascending=False
        )

        with filter_col2:
            st.metric(
                "当前筛选客户数量",
                f"{len(filtered_df):,}"
            )

        display_columns = [
            col for col in [
                "客户编号",
                "违约风险概率",
                "风险等级",
                "是否超过预警阈值",
                "年龄",
                "AMT_INCOME_TOTAL",
                "AMT_CREDIT"
            ]
            if col in filtered_df.columns
        ]

        st.dataframe(
            filtered_df[display_columns].head(100),
            width="stretch",
            hide_index=True
        )

        st.caption("表格最多展示前100名客户，下载文件包含当前筛选的全部客户。")

        # 下载区域
        download_col1, download_col2 = st.columns(2)

        with download_col1:
            st.download_button(
                label="⬇️ 下载当前筛选客户名单",
                data=filtered_df.to_csv(
                    index=False,
                    encoding="utf-8-sig"
                ),
                file_name="risk_customer_list.csv",
                mime="text/csv",
                width="stretch"
            )

        high_risk_export = profile_df[
            profile_df["风险等级"] == "高风险"
        ]

        with download_col2:
            st.download_button(
                label="⬇️ 单独下载高风险客户名单",
                data=high_risk_export.to_csv(
                    index=False,
                    encoding="utf-8-sig"
                ),
                file_name="high_risk_customers.csv",
                mime="text/csv",
                width="stretch"
            )

        st.caption(
            "说明：本系统预测结果来自公开数据集训练的机器学习模型，"
            "仅用于学习、分析与演示，不构成真实授信或金融决策依据。"
        )

    else:

        st.info("请先上传 CSV 文件，并点击「开始批量风险预测」。")
