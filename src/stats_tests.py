"""
Hypothesis testing and simple statistical models
- t-test between two groups
- one-way ANOVA across groups
- linear model summary via statsmodels (for interpretability)
"""

import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf

def ttest_independent(df: pd.DataFrame, numeric_col: str, group_col: str, group1, group2):
    a = df[df[group_col] == group1][numeric_col].dropna()
    b = df[df[group_col] == group2][numeric_col].dropna()
    tstat, pvalue = stats.ttest_ind(a, b, equal_var=False)
    return {'group1': group1, 'n1': len(a), 'mean1': float(a.mean()), 'std1': float(a.std()),
            'group2': group2, 'n2': len(b), 'mean2': float(b.mean()), 'std2': float(b.std()),
            't_stat': float(tstat), 'pvalue': float(pvalue)}

def anova_oneway(df: pd.DataFrame, numeric_col: str, group_col: str):
    groups = [g[numeric_col].dropna().values for _, g in df.groupby(group_col)]
    fstat, pvalue = stats.f_oneway(*groups)
    return {'F_stat': float(fstat), 'pvalue': float(pvalue)}

def linear_model_summary(df: pd.DataFrame, formula: str):
    # Example formula: 'Q("Happiness Score") ~ Q("Sleep Hours") + C(Q("Gender"))'
    model = smf.ols(formula=formula, data=df).fit()
    return model.summary()
