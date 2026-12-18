"""CSV loading, column-name cleaning and numeric coercion.

`load_dataset` is the single entry point `app.py` uses to turn an uploaded CSV
(or a path) into a DataFrame it can analyse: header names are normalised,
string columns that are really numbers are converted, and nothing else is
rewritten.
"""

import io
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

# Currency symbols, thousands separators and padding spaces around a number.
# Percentages are deliberately left alone: "45%" is not silently turned into 45.
_NUMERIC_NOISE = re.compile(r'[$,\u20b9\u20ac\u00a3\s]')


def _clean_column_names(columns) -> list:
    """Strip whitespace, drop byte-order marks, and de-duplicate names."""
    cleaned = []
    seen = {}
    for raw in columns:
        name = str(raw).replace('\ufeff', '').strip()
        if not name:
            name = 'column'
        if name in seen:
            seen[name] += 1
            name = f'{name}_{seen[name]}'
        else:
            seen[name] = 1
        cleaned.append(name)
    return cleaned


def _coerce_numeric(series: pd.Series) -> pd.Series:
    """Convert a string column to numbers only if every value converts.

    Values such as "$1,200" or " 42 " become numbers; blank strings are treated
    as missing. A column holding any real text ("Delhi", "12kg") is left as-is,
    so one stray label cannot wipe out a whole column.
    """
    text = series.astype('object').where(series.notna(), other=np.nan)
    text = text.map(lambda v: np.nan if isinstance(v, str) and not v.strip() else v)
    present = text.notna()
    if not present.any():
        return series

    stripped = text.astype(str).str.replace(_NUMERIC_NOISE, '', regex=True)
    converted = pd.to_numeric(stripped.replace('', np.nan), errors='coerce')
    if converted[present].notna().all():
        return converted
    return series


def load_dataset(source, clean_zeros: bool = False, zero_as_na_cols: list = None) -> pd.DataFrame:
    """Read a CSV from a path, a URL, or a file-like object (Streamlit UploadedFile).

    Applies generic sanitisation only: column names, numeric-looking string
    columns, and optionally zero-as-missing for named columns.
    """
    try:
        if isinstance(source, (str, Path)) or hasattr(source, 'read'):
            df = pd.read_csv(source)
        else:
            raise ValueError(f'Unsupported data source type: {type(source)}')

        if not isinstance(df, pd.DataFrame):
            raise ValueError('CSV reader did not return a table.')

        df.columns = _clean_column_names(df.columns)

        if clean_zeros and zero_as_na_cols:
            for col in zero_as_na_cols:
                if col in df.columns:
                    df[col] = df[col].replace(0, np.nan)

        for col in df.select_dtypes(include=['object']).columns:
            df[col] = _coerce_numeric(df[col])

        if df.shape[1] == 0:
            raise ValueError('The CSV has no columns.')
        if df.shape[0] == 0:
            raise ValueError('The CSV has no rows.')

        return df

    except Exception as e:
        raise RuntimeError(f'Failed to ingest dataset: {e}')


def save_dataset(df: pd.DataFrame, dest_path: str = 'data/uploaded_data.csv') -> str:
    """Saves a dataframe to a destination path, creating parent directories if needed."""
    try:
        os.makedirs(os.path.dirname(dest_path), exist_ok=True)
        df.to_csv(dest_path, index=False)
        return dest_path
    except Exception as e:
        raise RuntimeError(f'Failed to save dataset to {dest_path}: {e}')
