"""
Streamlit app to interactively explore the Mental Health dataset and run
examples of EDA, hypothesis tests, regression, and classification.
Run: streamlit run src/app.py
"""
import streamlit as st
import pandas as pd
from src.data_loader import load_dataset
from src.eda import basic_summary, missing_summary, top_value_counts, correlation_matrix
from src.viz import plot_histogram, plot_box_by_category, plot_heatmap_corr, plot_scatter_plotly
from src.stats_tests import ttest_independent, anova_oneway, linear_model_summary
from src.models import regression_pipeline, classification_pipeline
import matplotlib.pyplot as plt

st.set_page_config(page_title="Mental Health Lifestyle Explorer", layout='wide')

@st.cache_data
def load_data(path=None):
    return load_dataset(path)

st.title("Mental Health Lifestyle Explorer")

with st.sidebar:
    st.header("Data")
    uploaded = st.file_uploader("Upload CSV (optional)", type=['csv'])
    if uploaded:
        df = pd.read_csv(uploaded)
        # ensure canonical names via data_loader load path fallback
        df.columns = [c.strip() for c in df.columns]
        st.write(f"Using uploaded dataset: {uploaded.name}")
    else:
        st.write("Loading dataset from project data/ (uploaded file used if provided)")
        df = load_data()

st.sidebar.markdown(f"**Rows:** {len(df)}  \n**Columns:** {len(df.columns)}")
if st.sidebar.checkbox("Show raw data (first 200 rows)"):
    st.dataframe(df.head(200))

# --- EDA ---
st.header("Exploratory Data Analysis")
num, cat = basic_summary(df)['numeric'], basic_summary(df)['categorical']
st.subheader("Numeric summary (first 20 rows)")
st.dataframe(num.head(20))
st.subheader("Categorical summary")
st.dataframe(cat.head(20))

st.subheader("Missing values")
st.dataframe(missing_summary(df))

# Correlation heatmap
if not df.select_dtypes(include=['number']).empty:
    st.subheader("Numeric correlation heatmap")
    fig_corr = plot_heatmap_corr(df)
    st.pyplot(fig_corr)

# Visualizations
st.header("Visualizations")
cols_num = df.select_dtypes(include=['number']).columns.tolist()
cols_cat = df.select_dtypes(include=['object']).columns.tolist()

if cols_num:
    sel_num = st.selectbox("Select numeric column to view distribution", cols_num)
    if sel_num:
        fig_hist = plot_histogram(df, sel_num)
        st.pyplot(fig_hist)

if cols_num and cols_cat:
    st.subheader("Boxplot: numeric by category")
    numeric_choice = st.selectbox("Numeric column", cols_num, index=0, key='num1')
    cat_choice = st.selectbox("Category column", cols_cat, index=0, key='cat1')
    fig_box = plot_box_by_category(df, numeric_choice, cat_choice)
    st.pyplot(fig_box)

# Hypothesis testing
st.header("Hypothesis testing")
st.write("Example: compare Happiness Score between two mental health groups using independent t-test.")
if 'Happiness Score' in df.columns and 'Mental Health Condition' in df.columns:
    group_options = df['Mental Health Condition'].dropna().unique().tolist()
    g1 = st.selectbox("Group 1", group_options, index=0)
    g2 = st.selectbox("Group 2", group_options, index=1)
    if st.button("Run t-test"):
        res = ttest_independent(df, 'Happiness Score', 'Mental Health Condition', g1, g2)
        st.json(res)
else:
    st.info("Columns 'Happiness Score' and/or 'Mental Health Condition' missing for t-test example.")

# Regression
st.header("Regression: Predict Happiness Score")
if 'Happiness Score' in df.columns:
    default_numeric = ['Age','Sleep Hours','Work Hours per Week','Screen Time per Day (Hours)','Social Interaction Score']
    numeric_feats = [c for c in default_numeric if c in df.columns]
    cat_feats = [c for c in ['Gender','Exercise Level','Diet Type','Stress Level'] if c in df.columns]
    sel_numeric = st.multiselect("Numeric features", numeric_feats, default=numeric_feats)
    sel_categorical = st.multiselect("Categorical features", cat_feats, default=cat_feats)
    if st.button("Run regression (linear)"):
        out = regression_pipeline(df, 'Happiness Score', sel_numeric, sel_categorical)
        st.write(f"RMSE on test set: {out['rmse']:.4f}")
        st.subheader("Top coefficients")
        st.dataframe(out['coef_df'].head(30))
else:
    st.info("No 'Happiness Score' column found for regression.")

# Classification
st.header("Classification: Predict Mental Health Condition")
if 'Mental Health Condition' in df.columns:
    numeric_feats_cls = [c for c in ['Age','Sleep Hours','Work Hours per Week','Screen Time per Day (Hours)','Social Interaction Score'] if c in df.columns]
    cat_feats_cls = [c for c in ['Gender','Exercise Level','Diet Type','Stress Level'] if c in df.columns]
    sel_num_cls = st.multiselect("Numeric features (classification)", numeric_feats_cls, default=numeric_feats_cls)
    sel_cat_cls = st.multiselect("Categorical features (classification)", cat_feats_cls, default=cat_feats_cls)
    classifier_choice = st.selectbox("Classifier", ['rf', 'lr'])
    if st.button("Run classification"):
        out = classification_pipeline(df, 'Mental Health Condition', sel_num_cls, sel_cat_cls, classifier=classifier_choice)
        st.write(f"Accuracy: {out['accuracy']:.4f}")
        if out['auc'] is not None:
            st.write(f"AUC: {out['auc']:.4f}")
        if out['feat_importances'] is not None:
            st.subheader("Top feature importances")
            st.dataframe(out['feat_importances'].head(30))
        st.subheader("Classification report")
        st.json(out['report'])
else:
    st.info("No 'Mental Health Condition' column found for classification.")
