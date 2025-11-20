"""
EDA utilities: summary, missing, categorical counts, distribution summaries, correlation matrix,
additional statistical summaries, and filtering helpers.
"""
import pandas as pd
import numpy as np


# =========================================================
# 🟦 BASIC SUMMARIES (original + kept)
# =========================================================
def basic_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Descriptive statistics for numeric and object columns."""
    num = df.select_dtypes(include=[np.number]).describe().transpose()
    obj = df.select_dtypes(include=['object']).describe().transpose()

    if not obj.empty:
        obj['unique'] = df.select_dtypes(include=['object']).nunique()

    return {'numeric': num, 'categorical': obj}


def missing_summary(df: pd.DataFrame) -> pd.DataFrame:
    miss = df.isna().sum()
    pct = (miss / len(df) * 100).round(2)
    return pd.DataFrame({'missing_count': miss, 'missing_pct': pct}).sort_values('missing_pct', ascending=False)


def top_value_counts(df: pd.DataFrame, col: str, top_n: int = 10) -> pd.Series:
    if col not in df.columns:
        raise KeyError(f"{col} not in DataFrame")
    return df[col].value_counts(dropna=False).head(top_n)


def correlation_matrix(df: pd.DataFrame) -> pd.DataFrame:
    return df.select_dtypes(include=[np.number]).corr().round(3)


# =========================================================
# 🟩 ADVANCED STATISTICAL SUMMARIES (NEW)
# =========================================================
def detailed_numeric_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Return advanced numeric statistics: variance, skew, kurtosis, mode."""
    num_df = df.select_dtypes(include=[np.number])
    
    if num_df.empty:
        return pd.DataFrame()

    stats_df = pd.DataFrame({
        'mean': num_df.mean(),
        'median': num_df.median(),
        'mode': num_df.mode().iloc[0],
        'std': num_df.std(),
        'variance': num_df.var(),
        'skewness': num_df.skew(),
        'kurtosis': num_df.kurt()
    })

    return stats_df.round(4)


def detailed_categorical_stats(df: pd.DataFrame) -> dict:
    """Return frequency tables for each categorical column."""
    cat_df = df.select_dtypes(include=['object'])
    result = {}

    for col in cat_df.columns:
        counts = df[col].value_counts(dropna=False)
        perc = (counts / len(df) * 100).round(2)
        table = pd.DataFrame({'count': counts, 'percentage': perc})
        result[col] = table

    return result


# =========================================================
# 🟪 FILTER UTILITIES (NEW)
# =========================================================
def filter_numeric_range(df: pd.DataFrame, column: str, min_val: float, max_val: float) -> pd.DataFrame:
    """Filter rows where numeric column is within a given range."""
    if column not in df.columns:
        raise KeyError(f"{column} not found in DataFrame.")
    if not np.issubdtype(df[column].dtype, np.number):
        raise TypeError(f"{column} is not numeric.")
    return df[(df[column] >= min_val) & (df[column] <= max_val)]


def filter_categorical(df: pd.DataFrame, column: str, categories: list) -> pd.DataFrame:
    """Filter DataFrame based on category selection."""
    if column not in df.columns:
        raise KeyError(f"{column} not found in DataFrame.")
    return df[df[column].isin(categories)]


def multi_filter(df: pd.DataFrame, conditions: dict) -> pd.DataFrame:
    """
    Filter DataFrame using multiple conditions.
    Format:
    conditions = {
        "Age": (20, 40),                 # numeric range
        "Gender": ["Male", "Female"],    # categorical list
    }
    """
    filtered_df = df.copy()

    for col, rule in conditions.items():
        if col not in df.columns:
            continue

        if isinstance(rule, tuple) and len(rule) == 2:  # numeric range
            min_val, max_val = rule
            filtered_df = filter_numeric_range(filtered_df, col, min_val, max_val)

        elif isinstance(rule, list):  # category filter
            filtered_df = filter_categorical(filtered_df, col, rule)

    return filtered_df

