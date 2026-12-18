import numpy as np
import pandas as pd
import pytest

from deepinsight.data_ingest import load_dataset


def _write(tmp_path, text, name='data.csv'):
    path = tmp_path / name
    path.write_text(text, encoding='utf-8')
    return path


def test_column_names_are_stripped_and_numeric_strings_coerced(tmp_path):
    path = _write(
        tmp_path,
        ' Price ,Units,City\n"$1,200",3,Delhi\n"900",,Mumbai\n" 750 ",5,Delhi\n',
    )
    df = load_dataset(path)

    assert list(df.columns) == ['Price', 'Units', 'City']
    assert pd.api.types.is_numeric_dtype(df['Price'])
    assert df['Price'].tolist() == [1200, 900, 750]
    # A blank cell stays missing rather than blocking the conversion
    assert pd.api.types.is_numeric_dtype(df['Units'])
    assert df['Units'].tolist()[0] == 3
    assert np.isnan(df['Units'].tolist()[1])
    assert df['City'].tolist() == ['Delhi', 'Mumbai', 'Delhi']


def test_text_column_with_one_number_like_value_stays_text(tmp_path):
    path = _write(tmp_path, 'Weight,Note\n12,ok\n"12kg",heavy\n9,ok\n')
    df = load_dataset(path)

    assert df['Note'].dtype == object
    assert df['Note'].tolist() == ['ok', 'heavy', 'ok']


def test_byte_order_mark_and_colliding_names_are_cleaned(tmp_path):
    path = _write(tmp_path, '\ufeffPrice,Price ,Units\n1,2,3\n4,5,6\n')
    df = load_dataset(path)

    # BOM and padding are gone, and stripping 'Price ' onto 'Price' does not
    # leave two columns with the same name.
    assert list(df.columns) == ['Price', 'Price_2', 'Units']


def test_unsupported_source_type_raises(tmp_path):
    with pytest.raises(RuntimeError):
        load_dataset(12345)


def test_empty_csv_raises(tmp_path):
    path = _write(tmp_path, '')
    with pytest.raises(RuntimeError):
        load_dataset(path)
