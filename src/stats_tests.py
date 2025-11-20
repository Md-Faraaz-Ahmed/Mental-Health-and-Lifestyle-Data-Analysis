"""
Hypothesis testing:
- t-test (two groups)
- one-way ANOVA
- Levene’s test for equality of variances (NEW)
- Chi-square test for categorical independence (NEW)
- Linear regression model summary
"""

import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf
import numpy as np


def ttest_independent(df: pd.DataFrame, numeric_col: str, group_col: str,
                      group1, group2):
    a = df[df[group_col] == group1][numeric_col].dropna()
    b = df[df[group_col] == group2][numeric_col].dropna()

    tstat, pvalue = stats.ttest_ind(a, b, equal_var=False)

    return {
        'group1': group1, 'n1': len(a), 'mean1': float(a.mean()), 'std1': float(a.std()),
        'group2': group2, 'n2': len(b), 'mean2': float(b.mean()), 'std2': float(b.std()),
        't_stat': float(tstat), 'pvalue': float(pvalue)
    }


def anova_oneway(df: pd.DataFrame, numeric_col: str, group_col: str):
    groups = [g[numeric_col].dropna().values for _, g in df.groupby(group_col)]
    fstat, pvalue = stats.f_oneway(*groups)
    return {'F_stat': float(fstat), 'pvalue': float(pvalue)}


# NEW -----------------------------
def levene_test(df: pd.DataFrame, numeric_col: str, group_col: str):
    """
    Levene’s test: checks equal variances across groups.
    """
    groups = [g[numeric_col].dropna().values for _, g in df.groupby(group_col)]
    stat, pvalue = stats.levene(*groups)
    return {'Levene_stat': float(stat), 'pvalue': float(pvalue)}


def chi_square_test(df: pd.DataFrame, col1: str, col2: str):
    """
    Chi-square test of independence between two categorical variables.
    """
    contingency = pd.crosstab(df[col1], df[col2])
    chi2, p, dof, expected = stats.chi2_contingency(contingency)

    return {
        'chi2_stat': float(chi2),
        'pvalue': float(p),
        'dof': int(dof),
        'expected_freq': expected.tolist(),
        'table': contingency
    }


def linear_model_summary(df: pd.DataFrame, formula: str):
    model = smf.ols(formula=formula, data=df).fit()
    return model.summary()
