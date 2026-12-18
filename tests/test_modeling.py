import numpy as np
import pandas as pd
import pytest

from deepinsight.modeling import detect_task_type, train_model


def _classification_df(n=240, seed=0):
    rng = np.random.default_rng(seed)
    signal = rng.standard_normal(n)
    noise = rng.standard_normal(n)
    label = np.where(signal > 0, 'high', 'low')
    return pd.DataFrame({'signal': signal, 'noise': noise, 'label': label})


def _regression_df(n=240, seed=1):
    rng = np.random.default_rng(seed)
    signal = rng.standard_normal(n)
    noise = rng.standard_normal(n)
    target = 3.0 * signal + noise + 10.0
    return pd.DataFrame({'signal': signal, 'noise': noise, 'target': target})


def test_detect_task_type_for_classification():
    assert detect_task_type(pd.Series(['a', 'b', 'a'])) == 'classification'
    # A numeric column with few distinct values is treated as classification
    assert detect_task_type(pd.Series([1, 2, 1, 2, 1])) == 'classification'


def test_detect_task_type_for_regression():
    values = np.linspace(0.0, 100.0, 50)
    assert detect_task_type(pd.Series(values)) == 'regression'


def test_classification_end_to_end():
    df = _classification_df()
    res = train_model(df, target_col='label')

    assert res['task_type'] == 'Classification'
    assert res['n_splits'] == 5
    for name in ('Accuracy', 'F1-Score'):
        score = res['metrics'][name]
        assert set(score) == {'mean', 'std'}
        assert 0.0 <= score['mean'] <= 1.0
        assert score['std'] >= 0.0
    assert res['metrics']['Accuracy']['mean'] > 0.5

    # One SHAP row per held-out row, one column per feature
    assert res['shap_values'].shape == (len(df), 2)
    assert np.isfinite(res['shap_values']).all()


def test_regression_end_to_end():
    df = _regression_df()
    res = train_model(df, target_col='target')

    assert res['task_type'] == 'Regression'
    r2 = res['metrics']['R2 Score']
    rmse = res['metrics']['RMSE']
    assert -1.0 <= r2['mean'] <= 1.0
    assert rmse['mean'] >= 0.0
    assert r2['mean'] > 0.5  # the target is mostly a linear function of 'signal'
    assert res['shap_values'].shape == (len(df), 2)


def test_fold_count_drops_for_a_tiny_dataset():
    df = pd.DataFrame({
        'x': [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        'y': ['a', 'b', 'a', 'b', 'a', 'b'],
    })
    res = train_model(df, target_col='y')
    assert res['n_splits'] == 3  # 3 rows in the smallest class


def test_too_small_to_cross_validate_raises():
    df = pd.DataFrame({'x': [1.0, 2.0], 'y': ['a', 'b']})
    with pytest.raises(ValueError):
        train_model(df, target_col='y')


# --- Hyperparameter tuning -------------------------------------------------
# The search runs inside every fold, so these tests check three things: the
# winning settings come from the declared grid, the metrics are still the outer
# cross-validation numbers rather than the search's own score, and small tables
# still train (or fail) exactly as before.

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder

from deepinsight.modeling import _search_plan, _search_space, prepare_features


def test_search_returns_parameters_from_the_grid():
    df = _classification_df(n=160, seed=4)
    res = train_model(df, target_col='label')

    space = _search_space(is_classification=True)
    assert set(res['best_params']) == set(space)
    for name, value in res['best_params'].items():
        assert value in space[name]
    for params in res['fold_params']:
        assert set(params) == set(space)
        for name, value in params.items():
            assert value in space[name]

    # One search per outer fold, each with the planned candidate count
    assert len(res['fold_params']) == res['n_splits']
    n_iter, inner_folds = _search_plan(res['n_samples'])
    assert res['search']['n_iter'] == n_iter
    assert res['search']['inner_folds'] == inner_folds


def test_regression_search_uses_the_regression_grid():
    df = _regression_df(n=160, seed=6)
    res = train_model(df, target_col='target')

    space = _search_space(is_classification=False)
    for name, value in res['best_params'].items():
        assert value in space[name]
    assert res['search']['metric'] == 'neg_root_mean_squared_error'


def test_reported_metrics_are_the_outer_cross_validation_scores():
    """Rebuild each fold's model from the parameters the search chose and check
    the reported accuracy is the held-out mean, not the search's inner score."""
    df = _classification_df(n=160, seed=5)
    res = train_model(df, target_col='label')

    X = prepare_features(df.drop(columns=['label']))
    y = pd.Series(
        LabelEncoder().fit_transform(df['label'].astype(str)), index=df.index
    )
    splitter = StratifiedKFold(
        n_splits=res['n_splits'], shuffle=True, random_state=42
    )

    held_out = []
    for (train_idx, test_idx), params in zip(
        splitter.split(X, y), res['fold_params']
    ):
        model = RandomForestClassifier(random_state=42, **params)
        model.fit(X.iloc[train_idx], y.iloc[train_idx])
        held_out.append(
            accuracy_score(y.iloc[test_idx], model.predict(X.iloc[test_idx]))
        )

    assert res['metrics']['Accuracy']['mean'] == pytest.approx(
        float(np.mean(held_out)), abs=1e-3
    )
    # The search score is a different number, and it is not what the page shows
    # as the model's accuracy.
    assert res['search']['metric'] == 'f1_weighted'
    assert res['metrics']['Accuracy']['mean'] != res['search']['score']['mean']


def test_tiny_table_still_trains_with_tuning():
    df = pd.DataFrame({
        'x': [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        'y': ['a', 'b', 'a', 'b', 'a', 'b'],
    })
    res = train_model(df, target_col='y')

    assert res['n_splits'] == 3
    assert set(res['best_params']) == set(_search_space(is_classification=True))
    assert res['shap_values'].shape == (len(df), 1)


def test_search_budget_shrinks_as_the_table_grows():
    small_n_iter, small_folds = _search_plan(300)
    big_n_iter, big_folds = _search_plan(5_000)
    huge_n_iter, huge_folds = _search_plan(50_000)

    assert small_n_iter > big_n_iter >= huge_n_iter >= 3
    assert small_folds >= 2 and big_folds >= 2 and huge_folds >= 2
    # A larger table never gets a bigger search
    assert small_n_iter * small_folds > huge_n_iter * huge_folds


def test_final_model_is_built_with_the_chosen_parameters():
    res = train_model(_classification_df(n=120, seed=8), target_col='label')
    params = res['model'].get_params()
    for name, value in res['best_params'].items():
        assert params[name] == value
