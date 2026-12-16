import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
    r2_score,
    mean_squared_error
)
from sklearn.preprocessing import LabelEncoder
import joblib
import shap


def train_model(df: pd.DataFrame, target_col: str = None, test_size: float = 0.2, random_state: int = 42) -> dict:
    """Trains a RandomForest model dynamically based on the uploaded data and target column.

    Automatically switches between classification and regression.
    """
    if df.empty:
        raise ValueError("Provided dataset is empty.")

    # Default to the last column if target_col is omitted or invalid
    if target_col is None or target_col not in df.columns:
        target_col = df.columns[-1]

    # 1. Drop rows where target is missing
    clean_df = df.dropna(subset=[target_col]).copy()
    if clean_df.empty:
        raise ValueError(f"All values in target column '{target_col}' are null.")

    X = clean_df.drop(columns=[target_col])
    y = clean_df[target_col]

    # 2. Determine Task Type: Classification vs Regression
    is_classification = False
    if y.dtype == 'object' or str(y.dtype) == 'category' or y.nunique() <= 10:
        is_classification = True

    # 3. Preprocess Target (y)
    if is_classification:
        if y.dtype == 'object' or str(y.dtype) == 'category':
            le = LabelEncoder()
            y = le.fit_transform(y.astype(str))
    else:
        y = pd.to_numeric(y, errors='coerce')
        # Drop rows where regression target could not be converted to float
        valid_idx = y.notna()
        X = X.loc[valid_idx]
        y = y.loc[valid_idx]

    # 4. Preprocess Features (X)
    # One-hot encode categorical features & convert bools
    X = pd.get_dummies(X, drop_first=True)

    # Impute numeric missing values with median, fallback to 0
    numeric_cols = X.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) > 0:
        X[numeric_cols] = X[numeric_cols].fillna(X[numeric_cols].median())
    X = X.fillna(0)

    if X.shape[1] == 0:
        raise ValueError("No valid feature columns found for training.")

    # 5. Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    # 6. Model Training & Evaluation
    metrics = {}
    if is_classification:
        model = RandomForestClassifier(n_estimators=100, random_state=random_state)
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        
        metrics['Accuracy'] = round(float(accuracy_score(y_test, preds)), 4)
        metrics['F1-Score'] = round(float(f1_score(y_test, preds, average='weighted')), 4)

        # ROC-AUC if applicable
        try:
            probs = model.predict_proba(X_test)
            if len(np.unique(y)) == 2:
                metrics['ROC-AUC'] = round(float(roc_auc_score(y_test, probs[:, 1])), 4)
            else:
                metrics['ROC-AUC (ovr)'] = round(float(roc_auc_score(y_test, probs, multi_class='ovr')), 4)
        except Exception:
            pass  # Skip ROC-AUC if single-class in test split
    else:
        model = RandomForestRegressor(n_estimators=100, random_state=random_state)
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        
        metrics['R2 Score'] = round(float(r2_score(y_test, preds)), 4)
        metrics['RMSE'] = round(float(np.sqrt(mean_squared_error(y_test, preds))), 4)

    # 7. Save Artifact
    joblib.dump(model, 'model_rf.joblib')

    # 8. Compute SHAP Values
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)

    return {
        'model': model,
        'metrics': metrics,
        'X_test': X_test,
        'y_test': y_test,
        'shap_values': shap_values,
        'task_type': 'Classification' if is_classification else 'Regression'
    }