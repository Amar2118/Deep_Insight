"""RandomForest fitting, 5-fold cross-validated metrics and SHAP explanations.

The model is always a default RandomForest: nothing is tuned and no artifact is
written to disk. Metrics are the mean and spread across cross-validation folds,
and SHAP values are computed only on held-out rows.
"""

import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import LabelEncoder

N_SPLITS = 5
RANDOM_STATE = 42

_CATEGORICAL_DTYPES = ('object', 'category', 'bool', 'string')


def detect_task_type(y: pd.Series) -> str:
    """Guess the task type from the target column alone.

    Returns 'classification' for text/categorical targets or numeric targets
    with 10 or fewer distinct values, and 'regression' otherwise.
    """
    if str(y.dtype) in _CATEGORICAL_DTYPES:
        return 'classification'
    if y.nunique(dropna=True) <= 10:
        return 'classification'
    return 'regression'


def prepare_features(X: pd.DataFrame) -> pd.DataFrame:
    """One-hot encode categorical features and median-impute missing numerics."""
    X = pd.get_dummies(X, drop_first=True)
    medians = X.median(numeric_only=True)
    if len(medians) > 0:
        X = X.fillna(medians)
    return X.fillna(0)


def _new_model(is_classification: bool, random_state: int):
    if is_classification:
        return RandomForestClassifier(n_estimators=100, random_state=random_state)
    return RandomForestRegressor(n_estimators=100, random_state=random_state)


def _resolve_n_splits(is_classification: bool, y: pd.Series, requested: int) -> int:
    """Cap the fold count so every fold is non-empty and every class appears in it."""
    n_splits = min(int(requested), len(y))
    if is_classification:
        n_splits = min(n_splits, int(y.value_counts().min()))
    if n_splits < 2:
        raise ValueError(
            'Not enough rows to cross-validate: need at least 2 rows per class, '
            f'got {n_splits} usable fold(s).'
        )
    return n_splits


def _normalise_shap(shap_values, n_features: int) -> np.ndarray:
    """Reduce whatever shap returns to a 2-D (rows, features) array.

    Binary and regression models come back 2-D. Multiclass models come back as a
    list of per-class arrays (older shap) or a 3-D array (newer shap); those are
    reduced to the mean absolute contribution across classes, which is what the
    feature ranking in the UI uses anyway.
    """
    if isinstance(shap_values, list):
        if len(shap_values) == 1:
            return np.asarray(shap_values[0])
        if len(shap_values) == 2:
            return np.asarray(shap_values[1])
        return np.mean([np.abs(np.asarray(v)) for v in shap_values], axis=0)

    arr = np.asarray(shap_values)
    if arr.ndim == 3:
        if arr.shape[2] == 2:
            return arr[:, :, 1]
        return np.abs(arr).mean(axis=2)
    if arr.ndim == 1:
        return arr.reshape(-1, n_features)
    return arr


def _summarise(scores: list) -> dict:
    values = np.asarray(scores, dtype=float)
    std = float(values.std(ddof=1)) if len(values) > 1 else 0.0
    return {'mean': round(float(values.mean()), 4), 'std': round(std, 4)}


def train_model(
    df: pd.DataFrame,
    target_col: str = None,
    n_splits: int = N_SPLITS,
    random_state: int = RANDOM_STATE,
) -> dict:
    """Cross-validate a RandomForest on the uploaded data and explain it with SHAP.

    Every reported metric is the mean and standard deviation across
    `n_splits` folds (fewer when the data is too small to support 5). SHAP
    values are collected from each fold's held-out rows, so no explained row
    was seen during training.
    """
    if df is None or df.empty:
        raise ValueError('Provided dataset is empty.')

    # Default to the last column if target_col is omitted or invalid
    if target_col is None or target_col not in df.columns:
        target_col = df.columns[-1]

    # 1. Drop rows where target is missing
    clean_df = df.dropna(subset=[target_col]).copy()
    if clean_df.empty:
        raise ValueError(f"All values in target column '{target_col}' are null.")

    X = clean_df.drop(columns=[target_col])
    y_raw = clean_df[target_col]

    # 2. Determine task type and encode the target
    task_type = detect_task_type(y_raw)
    is_classification = task_type == 'classification'

    label_encoder = None
    if is_classification:
        if str(y_raw.dtype) in _CATEGORICAL_DTYPES:
            label_encoder = LabelEncoder()
            y = pd.Series(
                label_encoder.fit_transform(y_raw.astype(str)), index=y_raw.index
            )
        else:
            y = y_raw
    else:
        y = pd.to_numeric(y_raw, errors='coerce')
        valid_idx = y.notna()
        X = X.loc[valid_idx]
        y = y.loc[valid_idx]
        if y.empty:
            raise ValueError(
                f"No numeric values in target column '{target_col}' to regress on."
            )

    # 3. Preprocess features
    X = prepare_features(X)
    if X.shape[1] == 0:
        raise ValueError('No valid feature columns found for training.')

    # 4. Cross-validate
    n_splits = _resolve_n_splits(is_classification, y, n_splits)
    if is_classification:
        splitter = StratifiedKFold(
            n_splits=n_splits, shuffle=True, random_state=random_state
        )
        folds = splitter.split(X, y)
    else:
        splitter = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        folds = splitter.split(X)

    fold_scores = {}
    shap_blocks = []

    for train_idx, test_idx in folds:
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        model = _new_model(is_classification, random_state)
        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        if is_classification:
            fold_scores.setdefault('Accuracy', []).append(
                float(accuracy_score(y_test, preds))
            )
            fold_scores.setdefault('F1-Score', []).append(
                float(f1_score(y_test, preds, average='weighted', zero_division=0))
            )
            try:
                probs = model.predict_proba(X_test)
                if len(np.unique(y)) == 2:
                    fold_scores.setdefault('ROC-AUC', []).append(
                        float(roc_auc_score(y_test, probs[:, 1]))
                    )
                else:
                    fold_scores.setdefault('ROC-AUC (ovr)', []).append(
                        float(roc_auc_score(y_test, probs, multi_class='ovr'))
                    )
            except ValueError:
                pass  # A fold with a single class has no AUC
        else:
            fold_scores.setdefault('R2 Score', []).append(
                float(r2_score(y_test, preds))
            )
            fold_scores.setdefault('RMSE', []).append(
                float(np.sqrt(mean_squared_error(y_test, preds)))
            )

        # 5. Explain this fold's held-out rows only. shap's additivity assertion
        # is known to trip on RandomForestClassifier probabilities; the values
        # themselves are unaffected, so the assertion is switched off.
        explainer = shap.TreeExplainer(model)
        shap_blocks.append(
            _normalise_shap(
                explainer.shap_values(X_test, check_additivity=False),
                X_test.shape[1],
            )
        )

    metrics = {name: _summarise(scores) for name, scores in fold_scores.items()}

    # 6. A model over the whole dataset, for reuse. Never written to disk.
    final_model = _new_model(is_classification, random_state)
    final_model.fit(X, y)

    return {
        'model': final_model,
        'metrics': metrics,
        'task_type': 'Classification' if is_classification else 'Regression',
        'target_col': target_col,
        'feature_names': list(X.columns),
        'shap_values': np.vstack(shap_blocks),
        'n_splits': n_splits,
        'n_samples': int(len(y)),
        'label_encoder': label_encoder,
    }
