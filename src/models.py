"""
Machine learning pipelines:
- regression_pipeline: LinearRegression with StandardScaler
- classification_pipeline: RandomForest or LogisticRegression (multiclass supported via sklearn)
- utilities return metrics and models for inspection
"""
from typing import List, Dict, Any
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import mean_squared_error, accuracy_score, classification_report, roc_auc_score

def _prepare_features(df: pd.DataFrame, numeric_features: List[str], categorical_features: List[str], ohe: OneHotEncoder = None):
    X_num = df[numeric_features].fillna(df[numeric_features].median())
    X_cat_raw = df[categorical_features].fillna('Unknown').astype(str)
    if ohe is None:
        ohe = OneHotEncoder(sparse=False, drop='first', handle_unknown='ignore')
        X_cat = ohe.fit_transform(X_cat_raw)
    else:
        X_cat = ohe.transform(X_cat_raw)
    cat_names = ohe.get_feature_names_out(categorical_features)
    X = pd.concat([pd.DataFrame(X_num.reset_index(drop=True)), pd.DataFrame(X_cat, columns=cat_names)], axis=1)
    return X, ohe

def regression_pipeline(df: pd.DataFrame, target: str, numeric_features: List[str], categorical_features: List[str] = None, test_size: float = 0.2, random_state: int = 42) -> Dict[str, Any]:
    if categorical_features is None:
        categorical_features = []
    X, ohe = _prepare_features(df, numeric_features, categorical_features)
    y = df[target].fillna(df[target].median())
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    model = LinearRegression()
    model.fit(X_train_s, y_train)
    preds = model.predict(X_test_s)
    rmse = mean_squared_error(y_test, preds, squared=False)
    coef_df = pd.DataFrame({'feature': X.columns, 'coef': model.coef_}).sort_values('coef', key=lambda s: s.abs(), ascending=False)
    return {'model': model, 'scaler': scaler, 'ohe': ohe, 'rmse': rmse, 'coef_df': coef_df, 'y_test': y_test, 'preds': preds, 'X_test': X_test}

def classification_pipeline(df: pd.DataFrame, target: str, numeric_features: List[str], categorical_features: List[str] = None, classifier: str = 'rf', test_size: float = 0.2, random_state: int = 42) -> Dict[str, Any]:
    if categorical_features is None:
        categorical_features = []
    X, ohe = _prepare_features(df, numeric_features, categorical_features)
    y = df[target].astype(str)  # treat as string labels (works for multiclass)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    if classifier == 'lr':
        clf = LogisticRegression(max_iter=2000)
    else:
        clf = RandomForestClassifier(n_estimators=200, random_state=random_state)
    clf.fit(X_train_s, y_train)
    preds = clf.predict(X_test_s)
    acc = accuracy_score(y_test, preds)
    report = classification_report(y_test, preds, output_dict=True)
    # If binary and has predict_proba, compute AUC
    auc = None
    try:
        if len(clf.classes_) == 2:
            probs = clf.predict_proba(X_test_s)[:, 1]
            auc = float(roc_auc_score((y_test == clf.classes_[1]).astype(int), probs))
    except Exception:
        auc = None
    # feature importances for tree-based models
    feat_importances = None
    if hasattr(clf, 'feature_importances_'):
        feat_importances = pd.DataFrame({'feature': X.columns, 'importance': clf.feature_importances_}).sort_values('importance', ascending=False)
    return {'model': clf, 'scaler': scaler, 'ohe': ohe, 'accuracy': acc, 'auc': auc, 'report': report, 'feat_importances': feat_importances, 'y_test': y_test, 'preds': preds, 'X_test': X_test}
