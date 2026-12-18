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
