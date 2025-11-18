"""
EDA utilities: summary, missing, categorical counts, distribution summaries, correlation matrix.
"""
import pandas as pd
import numpy as np

def basic_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Descriptive statistics for numeric and object columns."""
    num = df.select_dtypes(include=[np.number]).describe().transpose()
    obj = df.select_dtypes(include=['object']).describe().transpose()
    # annotate counts of unique for object columns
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
