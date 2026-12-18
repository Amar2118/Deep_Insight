"""Rule-based hypotheses about a table.

These are fixed thresholds written out as sentences, not NLP and not a model:
three rules look at group means, Pearson correlation and skewness. Nothing here
is learned from data or from text.
"""

import pandas as pd
import numpy as np


def suggest_hypotheses_from_df(df: pd.DataFrame, target_col: str = None, n: int = 5) -> list[str]:
    """Writes up to `n` plain-English hypotheses from three fixed rules.

    The rules are: a group mean difference above 10% for a two-value target,
    a Pearson correlation of |r| >= 0.4 between numeric columns, and skewness
    beyond +/-1.5. No statistical test is performed.
    """
    hypotheses = []
    
    if df.empty:
        return ["Dataset is empty; cannot generate hypotheses."]

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    # If no target column is provided, default to the last column
    if target_col is None or target_col not in df.columns:
        target_col = df.columns[-1]

    # --- Strategy 1: Target-based group comparison (Binary / Discrete target) ---
    if target_col in df.columns and df[target_col].nunique() == 2:
        classes = df[target_col].dropna().unique()
        c0, c1 = classes[0], classes[1]
        
        for col in numeric_cols:
            if col == target_col:
                continue
            
            grp0 = df[df[target_col] == c0][col].dropna()
            grp1 = df[df[target_col] == c1][col].dropna()

            if len(grp0) > 0 and len(grp1) > 0:
                mean0, mean1 = grp0.mean(), grp1.mean()
                diff_pct = abs(mean1 - mean0) / (abs(mean0) + 1e-9)

                # Flag features where means differ by more than 10%
                if diff_pct > 0.10:
                    higher_grp = c1 if mean1 > mean0 else c0
                    hypotheses.append(
                        f"Higher **'{col}'** is associated with `{target_col} = {higher_grp}` "
                        f"(mean `{col}`: {mean1:.2f} for `{target_col}={c1}` vs {mean0:.2f} for `{target_col}={c0}`)."
                    )

    # --- Strategy 2: Numeric Feature Correlation Pairs ---
    if len(numeric_cols) >= 2:
        corr_matrix = df[numeric_cols].corr().abs()
        np.fill_diagonal(corr_matrix.values, np.nan)

        # Get top correlated unique pairs
        pairs = (
            corr_matrix.unstack()
            .dropna()
            .sort_values(ascending=False)
            .drop_duplicates()
        )

        for (col1, col2), corr_val in pairs.items():
            if col1 >= col2:  # Avoid mirrored duplicate pairs
                continue
            if corr_val >= 0.4:
                raw_corr = df[col1].corr(df[col2])
                direction = "positively" if raw_corr > 0 else "negatively"
                hypotheses.append(
                    f"**'{col1}'** and **'{col2}'** are strongly {direction} correlated "
                    f"(Pearson r = {raw_corr:.2f}), suggesting a shared underlying driver or interaction effect."
                )

    # --- Strategy 3: Skewness & Outlier Detection ---
    for col in numeric_cols:
        skew = df[col].skew()
        if pd.notna(skew) and abs(skew) > 1.5:
            skew_type = "right-skewed (high concentration of low values with extreme spikes)" if skew > 0 else "left-skewed"
            hypotheses.append(
                f"Feature **'{col}'** is heavily {skew_type} (skewness = {skew:.2f}), "
                f"indicating non-linear dynamics or outlier influence."
            )

    # Fallback if no specific patterns triggered
    if not hypotheses:
        hypotheses.append("No strong linear correlations or group differences detected at current thresholds.")

    return hypotheses[:n]