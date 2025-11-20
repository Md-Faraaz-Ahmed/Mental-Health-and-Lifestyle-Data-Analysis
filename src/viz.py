"""
Visualization utilities (matplotlib + plotly)
- plot_histogram
- plot_box_by_category
- plot_heatmap_corr
- plot_scatter_plotly (interactive)
- plot_pairplot (NEW)
"""

import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import pandas as pd


def plot_histogram(df: pd.DataFrame, col: str, bins: int = 30, show: bool = False):
    plt.figure(figsize=(8,4))
    sns.histplot(df[col].dropna(), bins=bins, kde=True)
    plt.xlabel(col)
    plt.title(f'Distribution: {col}')
    plt.tight_layout()
    if show:
        plt.show()
    return plt.gcf()


def plot_box_by_category(df: pd.DataFrame, numeric_col: str, cat_col: str,
                         rotate_xticks: bool = True, show: bool = False):
    plt.figure(figsize=(10,5))
    order = sorted(df[cat_col].dropna().unique())
    sns.boxplot(x=cat_col, y=numeric_col, data=df, order=order)
    plt.title(f"{numeric_col} by {cat_col}")
    if rotate_xticks:
        plt.xticks(rotation=45)
    plt.tight_layout()
    if show:
        plt.show()
    return plt.gcf()


def plot_heatmap_corr(df: pd.DataFrame, show: bool = False):
    corr = df.select_dtypes(include=['number']).corr()
    plt.figure(figsize=(10,8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap='coolwarm')
    plt.title('Numeric Correlation Matrix')
    plt.tight_layout()
    if show:
        plt.show()
    return plt.gcf()


def plot_scatter_plotly(df: pd.DataFrame, x: str, y: str, color: str = None):
    return px.scatter(df, x=x, y=y, color=color, hover_data=df.columns)


# NEW -----------------------------
def plot_pairplot(df: pd.DataFrame, hue: str = None):
    """
    Pairplot for exploring relationships among variables.
    """
    numeric_df = df.select_dtypes(include=['number'])
    if numeric_df.shape[1] == 0:
        raise ValueError("No numeric columns available for pairplot.")
    return sns.pairplot(df, hue=hue, diag_kind="kde")
