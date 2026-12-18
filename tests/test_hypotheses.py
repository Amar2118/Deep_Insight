import numpy as np
import pandas as pd

from deepinsight.hypotheses import suggest_hypotheses_from_df


def _binary_target_df():
    """'amount' separates the two classes by far more than 10%."""
    return pd.DataFrame({
        'amount': [10.0, 11.0, 9.0, 10.5, 100.0, 102.0, 98.0, 101.0],
        'noise': [1.0, 2.0, 1.5, 1.8, 1.1, 2.2, 1.6, 1.9],
        'churned': ['no', 'no', 'no', 'no', 'yes', 'yes', 'yes', 'yes'],
    })


def test_group_mean_rule_fires():
    hyps = suggest_hypotheses_from_df(_binary_target_df(), target_col='churned')
    assert any("Higher **'amount'**" in h for h in hyps)


def test_group_mean_rule_does_not_fire_when_means_match():
    df = _binary_target_df()
    df['amount'] = [10.0, 11.0, 9.0, 10.5, 10.0, 11.0, 9.0, 10.5]
    hyps = suggest_hypotheses_from_df(df, target_col='churned')
    assert not any("Higher **'amount'**" in h for h in hyps)


def test_correlation_rule_fires():
    base = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
    df = pd.DataFrame({'a': base, 'b': base * 2.0, 'c': base[::-1]})
    hyps = suggest_hypotheses_from_df(df, target_col='a')
    assert any('strongly' in h and 'correlated' in h for h in hyps)


def test_skew_rule_fires_on_skewed_column():
    df = pd.DataFrame({
        'skewed': [1.0] * 20 + [50.0],
        'flat': [5.0, 6.0, 4.0, 5.5, 4.5] * 4 + [5.0],
    })
    hyps = suggest_hypotheses_from_df(df, target_col='flat')
    assert any("'skewed'" in h and 'skewness' in h for h in hyps)


def test_fallback_when_nothing_crosses_the_thresholds():
    rng = np.random.default_rng(7)
    values = rng.standard_normal((300, 3))
    df = pd.DataFrame(values, columns=['a', 'b', 'target'])
    hyps = suggest_hypotheses_from_df(df, target_col='target')
    assert hyps == [
        'No strong linear correlations or group differences detected at current thresholds.'
    ]


def test_returns_at_most_n_hypotheses():
    rng = np.random.default_rng(3)
    base = rng.standard_normal(200)
    df = pd.DataFrame({
        'a': base,
        'b': base * 1.01,
        'c': base * 1.02,
        'd': base * 1.03,
        'churned': (base > 0).astype(int),
    })
    assert len(suggest_hypotheses_from_df(df, target_col='churned', n=2)) == 2
