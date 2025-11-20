import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    mean_squared_error,
    accuracy_score,
    classification_report,
    roc_auc_score
)


# ======================================================================
# INTERNAL FEATURE PREPARATION
# ======================================================================

def _prepare_features(df, numeric_features, categorical_features):
    """
    Creates preprocessing transformer and returns transformed X + fitted encoder.
    Compatible with older sklearn versions.
    """

    # Fix: OneHotEncoder parameter for sklearn < 1.2
    # new sklearn:  OneHotEncoder(sparse_output=False)
    # old sklearn:  OneHotEncoder(sparse=False)
    try:
        ohe = OneHotEncoder(
            sparse_output=False,
            drop="first",
            handle_unknown="ignore"
        )
    except TypeError:
        # fallback for older versions
        ohe = OneHotEncoder(
            sparse=False,
            drop="first",
            handle_unknown="ignore"
        )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", numeric_features),
            ("cat", ohe, categorical_features)
        ],
        remainder="drop"
    )

    X = preprocessor.fit_transform(df[numeric_features + categorical_features])
    return X, preprocessor


# ======================================================================
# REGRESSION PIPELINE
# ======================================================================

def regression_pipeline(df, target_col, numeric_features, categorical_features):
    """
    Fits a linear regression model using prepared numeric+categorical features.
    Returns RMSE, coefficients, and model.
    """

    df = df.dropna(subset=[target_col])
    y = df[target_col]

    X, preprocessor = _prepare_features(df, numeric_features, categorical_features)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    # FIX: RMSE compatible with ALL sklearn versions
    mse = mean_squared_error(y_test, preds)
    rmse = np.sqrt(mse)

    # Extract feature names
    try:
        # sklearn >= 1.0
        feature_names = preprocessor.get_feature_names_out()
    except:
        # backward compatibility
        num = numeric_features
        cat = []

        if hasattr(preprocessor.named_transformers_["cat"], "get_feature_names"):
            encoded = preprocessor.named_transformers_["cat"].get_feature_names(categorical_features)
            cat = list(encoded)

        feature_names = num + cat

    coef_df = pd.DataFrame({
        "feature": feature_names,
        "coefficient": model.coef_
    }).sort_values(by="coefficient", key=abs, ascending=False)

    return {
        "rmse": rmse,
        "model": model,
        "coef_df": coef_df
    }


# ======================================================================
# CLASSIFICATION PIPELINE
# ======================================================================

def classification_pipeline(
    df,
    target_col,
    numeric_features,
    categorical_features,
    classifier="rf"
):
    """
    Runs classification (RF or Logistic Regression) with feature preprocessing.
    Returns accuracy, AUC, feature importances, and classification report.
    """

    df = df.dropna(subset=[target_col])
    y = df[target_col]

    X, preprocessor = _prepare_features(df, numeric_features, categorical_features)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    if classifier == "rf":
        model = RandomForestClassifier(
            n_estimators=200,
            random_state=42
        )
    else:
        model = LogisticRegression(
            max_iter=2000,
            solver="lbfgs"
        )

    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    accuracy = accuracy_score(y_test, preds)

    # AUC (for multi-class or binary)
    try:
        probas = model.predict_proba(X_test)
        auc = roc_auc_score(y_test, probas, multi_class="ovr")
    except:
        auc = None

    # Feature importances
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        importances = np.abs(model.coef_).flatten()
    else:
        importances = None

    # Build feature importance table
    if importances is not None:
        try:
            feature_names = preprocessor.get_feature_names_out()
        except:
            feature_names = numeric_features + categorical_features

        feat_df = pd.DataFrame({
            "feature": feature_names,
            "importance": importances
        }).sort_values(by="importance", ascending=False)
    else:
        feat_df = None

    report = classification_report(y_test, preds, output_dict=True)

    return {
        "accuracy": accuracy,
        "auc": auc,
        "feat_importances": feat_df,
        "report": report,
        "model": model
    }
