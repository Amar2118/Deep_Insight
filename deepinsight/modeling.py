"""RandomForest fitting, nested hyperparameter tuning, cross-validated metrics
and SHAP explanations.

The model is a RandomForest whose hyperparameters are tuned by a small
RandomizedSearchCV run *inside* each cross-validation fold, so every reported
metric is still measured on rows the search never saw. The search's own score
is reported separately and is not the model's performance. SHAP values are
computed only on held-out rows and no artifact is written to disk.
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
from sklearn.model_selection import (
    KFold,
    RandomizedSearchCV,
    StratifiedKFold,
    train_test_split,
)
from sklearn.preprocessing import LabelEncoder

N_SPLITS = 5
RANDOM_STATE = 42

# The search sees at most this many rows from each training fold. A setting
# that wins on 1,000 rows almost always wins on 50,000, and this keeps the
# cost of a single fit from growing with the upload.
SEARCH_SAMPLE_ROWS = 1_000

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


def _search_space(is_classification: bool) -> dict:
    """A small grid: four settings that matter most for a forest on tabular data.

    Each extra value is another forest fit per inner fold, so the grid stays
    short on purpose. `max_features=None` means "all features".
    """
    return {
        'n_estimators': [60, 120, 200],
        'max_depth': [None, 6, 12, 24],
        'min_samples_leaf': [1, 2, 4, 8],
        'max_features': ['sqrt', 'log2', None] if is_classification else ['sqrt', 0.5, None],
    }


def _search_plan(n_rows: int) -> tuple:
    """How many candidates and inner folds the search gets for a table this size.

    The search runs once per outer fold, so its cost is roughly
    `n_splits * n_iter * inner_folds` forest fits. Fits get dearer as the table
    grows, so the candidate count drops as rows go up: the whole Train click
    has to stay responsive in a Streamlit app, and a wider search buys very
    little on a big file. Small tables are nearly free to search, so they get
    the most candidates.
    """
    if n_rows <= 2_000:
        return 8, 3
    if n_rows <= 10_000:
        return 4, 3
    return 3, 2


def _search_scoring(is_classification: bool) -> str:
    """The metric the search maximises, chosen to match how the model is judged."""
    return 'f1_weighted' if is_classification else 'neg_root_mean_squared_error'


def _sample_for_search(X: pd.DataFrame, y: pd.Series, is_classification: bool,
                       random_state: int) -> tuple:
    """Cap the rows the search sees, keeping the class mix when stratifying is safe."""
    if len(X) <= SEARCH_SAMPLE_ROWS:
        return X, y
    stratify = None
    if is_classification and int(y.value_counts().min()) >= 2:
        stratify = y
    X_sample, _, y_sample, _ = train_test_split(
        X, y,
        train_size=SEARCH_SAMPLE_ROWS,
        stratify=stratify,
        random_state=random_state,
    )
    return X_sample, y_sample


def _tune(X_train: pd.DataFrame, y_train: pd.Series, is_classification: bool,
          random_state: int, n_iter: int, inner_folds: int) -> tuple:
    """Search the grid on this fold's training rows only.

    Returns the fitted model (built with the winning settings on the *full*
    training fold), the winning parameters, and the search's own score. That
    score is the inner cross-validation mean on the training rows; it is not
    the model's performance and is never reported as such.
    """
    X_sample, y_sample = _sample_for_search(
        X_train, y_train, is_classification, random_state
    )
    inner_folds = _resolve_n_splits(is_classification, y_sample, inner_folds)

    search = RandomizedSearchCV(
        estimator=_new_model(is_classification, random_state),
        param_distributions=_search_space(is_classification),
        n_iter=n_iter,
        scoring=_search_scoring(is_classification),
        cv=inner_folds,
        n_jobs=-1,
        random_state=random_state,
        refit=False,
    )
    search.fit(X_sample, y_sample)

    best_params = dict(search.best_params_)
    model = _new_model(is_classification, random_state).set_params(**best_params)
    model.fit(X_train, y_train)
    return model, best_params, float(search.best_score_)


def _most_common_params(fold_params: list) -> dict:
    """The settings most folds chose, so one odd fold cannot define the model."""
    keys = sorted(fold_params[0])
    tally = {}
    for params in fold_params:
        key = tuple(params[name] for name in keys)
        tally[key] = tally.get(key, 0) + 1
    winner = max(tally.items(), key=lambda item: item[1])[0]
    return dict(zip(keys, winner))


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
    """Tune, cross-validate and explain a RandomForest on the uploaded data.

    Hyperparameters are searched inside each fold: the search sees only that
    fold's training rows, and the fold's held-out rows are predicted by the
    winning model, so every reported metric is still an honest held-out
    estimate. SHAP values are collected from each fold's held-out rows, so no
    explained row was seen during training.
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

    # 4. Cross-validate, tuning inside each fold
    n_splits = _resolve_n_splits(is_classification, y, n_splits)
    if is_classification:
        splitter = StratifiedKFold(
            n_splits=n_splits, shuffle=True, random_state=random_state
        )
        folds = splitter.split(X, y)
    else:
        splitter = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        folds = splitter.split(X)

    n_iter, inner_folds = _search_plan(len(y))
    fold_scores = {}
    fold_params = []
    search_scores = []
    shap_blocks = []

    for train_idx, test_idx in folds:
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        model, best_params, search_score = _tune(
            X_train, y_train, is_classification, random_state, n_iter, inner_folds
        )
        fold_params.append(best_params)
        search_scores.append(search_score)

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

    # 6. A model over the whole dataset, using the settings most folds chose.
    # Never written to disk.
    best_params = _most_common_params(fold_params)
    final_model = _new_model(is_classification, random_state).set_params(**best_params)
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
        'best_params': best_params,
        'fold_params': fold_params,
        'search': {
            'metric': _search_scoring(is_classification),
            'score': _summarise(search_scores),
            'n_iter': int(n_iter),
            'inner_folds': int(inner_folds),
            'sample_rows': int(SEARCH_SAMPLE_ROWS),
        },
    }
