import os
import io
import pandas as pd
import numpy as np


def load_dataset(source, clean_zeros: bool = False, zero_as_na_cols: list = None) -> pd.DataFrame:
    """Dynamically ingests a dataset from a file path, file-like buffer (Streamlit UploadedFile),

    or URL, and applies generic type sanitization.
    """
    try:
        if isinstance(source, (str, io.BytesIO, io.StringIO)) or hasattr(source, 'read'):
            df = pd.read_csv(source)
        else:
            raise ValueError(f"Unsupported data source type: {type(source)}")

        # Strip whitespace from column names
        df.columns = df.columns.astype(str).str.strip()

        # Handle specific columns where 0 represents missing values (optional)
        if clean_zeros and zero_as_na_cols:
            for col in zero_as_na_cols:
                if col in df.columns:
                    df[col] = df[col].replace(0, np.nan)

        # Dynamic type inference: attempt numeric conversion for object columns where applicable
        for col in df.select_dtypes(include=['object']).columns:
            # Try converting string numbers with commas/currency symbols
            cleaned_col = df[col].astype(str).str.replace(r'[\$,]', '', regex=True)
            converted = pd.to_numeric(cleaned_col, errors='ignore')
            if not isinstance(converted, pd.DataFrame) and converted.dtype != df[col].dtype:
                df[col] = converted

        return df

    except Exception as e:
        raise RuntimeError(f"Failed to ingest dataset: {e}")


def save_dataset(df: pd.DataFrame, dest_path: str = 'data/uploaded_data.csv') -> str:
    """Saves a dataframe to a destination path, creating parent directories if needed."""
    try:
        os.makedirs(os.path.dirname(dest_path), exist_ok=True)
        df.to_csv(dest_path, index=False)
        return dest_path
    except Exception as e:
        raise RuntimeError(f"Failed to save dataset to {dest_path}: {e}")