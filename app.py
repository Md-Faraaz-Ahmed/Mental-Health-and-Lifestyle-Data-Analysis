"""
Streamlit app to interactively explore the Mental Health dataset and run
EDA, visualizations, hypothesis testing, regression, and classification.
"""

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

# ------------------------ Imports From Modules ------------------------
from src.data_loader import load_dataset
from src.eda import (
    basic_summary,
    missing_summary,
    top_value_counts,
    correlation_matrix,
)
from src.viz import (
    plot_histogram,
    plot_box_by_category,
    plot_heatmap_corr,
    plot_scatter_plotly,
    plot_pairplot,
)
from src.stats_tests import (
    ttest_independent,
    anova_oneway,
    chi_square_test,
    levene_test,
    linear_model_summary,
)
from src.models import regression_pipeline, classification_pipeline


# ======================================================
# PAGE CONFIG
# ======================================================
st.set_page_config(page_title="Mental Health Lifestyle Explorer", layout='wide')

@st.cache_data
def load_data(path=None):
    return load_dataset(path)

st.title("Mental Health Lifestyle Explorer")



# ======================================================
# LOAD DATA
# ======================================================
with st.sidebar:
    st.header("Upload / Load Dataset")

    uploaded = st.file_uploader("Upload CSV (optional)", type=['csv'])

    if uploaded:
        df = pd.read_csv(uploaded)
        df.columns = [c.strip() for c in df.columns]
        st.write(f"Using uploaded dataset: {uploaded.name}")
    else:
        df = load_data()
        st.write("Loaded default dataset.")

st.sidebar.markdown(f"**Rows:** {len(df)}  \n**Columns:** {len(df.columns)}")



# ======================================================
# 🔄 INTERACTIVE ROW PAGINATION
# ======================================================
st.header("Exploratory Data Analysis (Interactive Preview)")

st.subheader("🔎 Browse dataset rows with pagination")

page_size = st.number_input("Rows per page:", min_value=5, max_value=100, value=20)

max_index = max(0, len(df) - page_size)

jump_to = st.number_input(
    "Jump to row index:",
    min_value=0,
    max_value=max_index,
    value=0,
    step=page_size
)

# Session State
if "eda_start" not in st.session_state:
    st.session_state.eda_start = jump_to

if jump_to != st.session_state.eda_start:
    st.session_state.eda_start = jump_to

col_prev, col_next = st.columns(2)

with col_prev:
    if st.button("⬅️ Previous"):
        st.session_state.eda_start = max(0, st.session_state.eda_start - page_size)

with col_next:
    if st.button("➡️ Next"):
        st.session_state.eda_start = min(max_index, st.session_state.eda_start + page_size)

start = st.session_state.eda_start
end = start + page_size

st.write(f"Showing rows **{start} → {end}** of {len(df)}")
st.dataframe(df.iloc[start:end])



# ======================================================
# ADVANCED EDA
# ======================================================
st.header("Advanced EDA")

num_cols = df.select_dtypes(include=['number']).columns.tolist()
cat_cols = df.select_dtypes(include=['object']).columns.tolist()

col1, col2, col3 = st.columns(3)

with col1:
    selected_num = st.multiselect("Numeric Columns (Scatter)", num_cols, default=num_cols[:2])

with col2:
    selected_cat = st.selectbox("Categorical Column (Value Counts)", cat_cols if cat_cols else [None])

with col3:
    hue_pairplot = st.selectbox("Pairplot Hue (optional)", [None] + cat_cols)



# Value counts
if selected_cat:
    st.subheader(f"Value Counts: {selected_cat}")
    st.dataframe(top_value_counts(df, selected_cat, top_n=20))



# Scatter Plot
if len(selected_num) == 2:
    st.subheader("Interactive Scatter Plot")
    fig_scatter = plot_scatter_plotly(df, selected_num[0], selected_num[1])
    st.plotly_chart(fig_scatter, use_container_width=True)



# ======================================================
# PAIRPLOT
# ======================================================
if st.checkbox("Show Pairplot (Seaborn)", value=False):
    st.subheader("Pairplot")
    fig_pair = plot_pairplot(df, hue=hue_pairplot)
    st.pyplot(fig_pair)



# ======================================================
# SUMMARY STATISTICS
# ======================================================
st.header("Summary Statistics")

summary = basic_summary(df)

st.subheader("Numeric Summary")
st.dataframe(summary['numeric'])

st.subheader("Categorical Summary")
st.dataframe(summary['categorical'])

st.subheader("Missing Values")
st.dataframe(missing_summary(df))



# ======================================================
# CORRELATION MATRIX
# ======================================================
if not df.select_dtypes(include=['number']).empty:
    st.subheader("Correlation Heatmap")
    fig_corr = plot_heatmap_corr(df)
    st.pyplot(fig_corr)



# ======================================================
# VISUALIZATION SECTION
# ======================================================
st.header("Visualizations")

if num_cols:
    sel_num = st.selectbox("Histogram: Select Numeric Column", num_cols)
    fig_hist = plot_histogram(df, sel_num)
    st.pyplot(fig_hist)

if num_cols and cat_cols:
    st.subheader("Boxplot: Numeric vs Category")
    numeric_choice = st.selectbox("Numeric column", num_cols, key='box_num')
    cat_choice = st.selectbox("Category column", cat_cols, key='box_cat')
    fig_box = plot_box_by_category(df, numeric_choice, cat_choice)
    st.pyplot(fig_box)



# ======================================================
# HYPOTHESIS TESTING
# ======================================================
st.header("Hypothesis Testing")

with st.expander("📌 t-test (Two Group Mean Comparison)"):
    if num_cols and cat_cols:
        t_num = st.selectbox("Numeric column (t-test)", num_cols)
        t_cat = st.selectbox("Grouping column", cat_cols)
        groups = df[t_cat].dropna().unique().tolist()

        if len(groups) >= 2:
            g1 = st.selectbox("Group 1", groups)
            g2 = st.selectbox("Group 2", groups)

            if st.button("Run t-test"):
                st.json(ttest_independent(df, t_num, t_cat, g1, g2))
        else:
            st.info("Need at least two groups.")

with st.expander("📌 One-way ANOVA"):
    if num_cols and cat_cols:
        a_num = st.selectbox("Numeric column (ANOVA)", num_cols)
        a_cat = st.selectbox("Group column (ANOVA)", cat_cols)

        if st.button("Run ANOVA"):
            st.json(anova_oneway(df, a_num, a_cat))



# NEW ------------------------------------------
with st.expander("📌 Levene Test (Variance Equality)"):
    if num_cols and cat_cols:
        l_num = st.selectbox("Numeric column (Levene)", num_cols)
        l_cat = st.selectbox("Category column (Levene)", cat_cols)

        if st.button("Run Levene Test"):
            st.json(levene_test(df, l_num, l_cat))



with st.expander("📌 Chi-square Test (Categorical Independence)"):
    if len(cat_cols) >= 2:
        c1 = st.selectbox("Categorical column 1", cat_cols)
        c2 = st.selectbox("Categorical column 2", cat_cols, index=1)

        if st.button("Run Chi-square Test"):
            res = chi_square_test(df, c1, c2)
            st.json({
                "chi2": res["chi2_stat"],
                "pvalue": res["pvalue"],
                "dof": res["dof"]
            })
            st.subheader("Contingency Table")
            st.dataframe(res["table"])
    else:
        st.info("Need at least 2 categorical columns.")



# ======================================================
# LINEAR REGRESSION (Pipeline)
# ======================================================
st.header("Regression — Predict Happiness Score")

if "Happiness Score" in df.columns:
    default_numeric = [
        "Age", "Sleep Hours", "Work Hours per Week",
        "Screen Time per Day (Hours)", "Social Interaction Score"
    ]
    numeric_feats = [c for c in default_numeric if c in df.columns]
    cat_feats = [
        c for c in ["Gender", "Exercise Level", "Diet Type", "Stress Level"]
        if c in df.columns
    ]

    # ---------------------- FIXED: UNIQUE KEYS ----------------------
    sel_numeric = st.multiselect(
        "Numeric features",
        numeric_feats,
        default=numeric_feats,
        key="reg_numeric_features_selector"
    )

    sel_categorical = st.multiselect(
        "Categorical features",
        cat_feats,
        default=cat_feats,
        key="reg_categorical_features_selector"
    )
    # -----------------------------------------------------------------

    if st.button("Run Linear Regression"):
        out = regression_pipeline(df, "Happiness Score", sel_numeric, sel_categorical)
        st.write(f"RMSE: {out['rmse']:.4f}")
        st.subheader("Top Coefficients")
        st.dataframe(out["coef_df"].head(30))
else:
    st.info("'Happiness Score' not found.")



# ======================================================
# CLASSIFICATION
# ======================================================
st.header("Classification — Predict Mental Health Condition")

if "Mental Health Condition" in df.columns:
    num_cls = [
        "Age", "Sleep Hours", "Work Hours per Week",
        "Screen Time per Day (Hours)", "Social Interaction Score"
    ]
    numeric_feats_cls = [c for c in num_cls if c in df.columns]
    cat_feats_cls = [
        c for c in ["Gender", "Exercise Level", "Diet Type", "Stress Level"]
        if c in df.columns
    ]

    # ---------------------- FIXED: UNIQUE KEYS ----------------------
    sel_num_cls = st.multiselect(
        "Numeric features",
        numeric_feats_cls,
        default=numeric_feats_cls,
        key="cls_numeric_features_selector"
    )

    sel_cat_cls = st.multiselect(
        "Categorical features",
        cat_feats_cls,
        default=cat_feats_cls,
        key="cls_categorical_features_selector"
    )
    # -----------------------------------------------------------------

    classifier_choice = st.selectbox("Classifier", ["rf", "lr"])

    if st.button("Run Classification"):
        out = classification_pipeline(
            df,
            "Mental Health Condition",
            sel_num_cls,
            sel_cat_cls,
            classifier=classifier_choice,
        )

        st.write(f"Accuracy: {out['accuracy']:.4f}")
        if out["auc"] is not None:
            st.write(f"AUC: {out['auc']:.4f}")

        if out["feat_importances"] is not None:
            st.subheader("Feature Importances")
            st.dataframe(out["feat_importances"].head(30))

        st.subheader("Classification Report")
        st.json(out["report"])
else:
    st.info("'Mental Health Condition' not found.")
