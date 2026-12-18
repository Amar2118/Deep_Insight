# DeepInsight

A Streamlit app that takes a CSV it has never seen and does a first pass on it: summary statistics, a correlation heatmap, plain-English hypotheses, and a RandomForest model with tuned hyperparameters, cross-validated metrics and SHAP explanations.

## What it does

Upload a CSV in the sidebar and pick the column to predict. The app defaults to the last column and runs four sections:

1. A sample of the uploaded data.
2. Automated EDA: `describe()` for every column, plus a correlation heatmap of the numeric ones.
3. Hypotheses written as sentences by simple rules (below).
4. A trained model with tuned hyperparameters, 5-fold cross-validated metrics, and the top 10 features ranked by mean absolute SHAP value.

No column names are hardcoded anywhere, so it runs on any table.

## How it works

- **Loading** (`deepinsight/data_ingest.py`) is the only path from CSV to DataFrame. Column names are stripped of padding and byte-order marks and de-duplicated; string columns whose values are all numbers (`"$1,200"`, `" 750 "`) are converted to numbers; blanks become missing values. A column that holds any real text is left as text, so one stray label cannot wipe out a column.
- **Hypotheses** (`deepinsight/hypotheses.py`) are rule-based, not an LLM and not NLP. Three rules fire: for a two-value target, any numeric column whose group means differ by more than 10%; any numeric pair correlated at |r| >= 0.4; any numeric column with skew beyond +/-1.5. It returns up to five, or one line saying nothing crossed the thresholds.
- **Task type** (`deepinsight/modeling.py`) is guessed from the target column: a text or category column, or one with 10 or fewer distinct values, means classification; otherwise regression. Categorical features are one-hot encoded and missing numerics filled with the column median.
- **Model** is a RandomForest whose settings are tuned by a small `RandomizedSearchCV` run inside every fold (see Tuning below), scored by 5-fold cross-validation. Classification reports accuracy, weighted F1 and ROC-AUC; regression reports R2 and RMSE. Every metric is the mean and the standard deviation across folds. Very small tables get fewer folds (one per row of the rarest class, minimum 2), and a table that cannot support 2 folds is rejected with a clear error.
- **Tuning** (`deepinsight/modeling.py`) searches `n_estimators`, `max_depth`, `min_samples_leaf` and `max_features` with `RandomizedSearchCV`, run inside each outer fold on that fold's training rows only. The winning settings are refit on the whole training fold and used to predict the held-out rows, so the metrics table is still an honest held-out estimate; the search's own score is shown separately and labelled a tuning score, never as the model's performance. The search maximises weighted F1 for classification and negative RMSE for regression. The model kept in the result uses the settings most folds chose.
- **Runtime bound**: a Train click has to stay responsive, so the search is sized by the table. Each fold's search sees at most 1,000 rows, and the candidate count drops as rows go up: 8 candidates under 2,000 rows, 4 up to 10,000, and 3 with 2 inner folds above that. Fits run with `n_jobs=-1`. On a single-core machine a 5,000-row, 8-column CSV finishes the whole click (tuning, metrics and SHAP) in about 44 seconds; on a multi-core machine the search parallelises and is much quicker.
- **Explanations** come from `shap.TreeExplainer`, run inside each fold on that fold's held-out rows only, so no explained row was in the model that explains it. The ranking is the mean |SHAP| over all held-out rows. For multiclass targets the per-class values are averaged.
- **Nothing is written to disk.** The model lives in memory for the page session.

## Tuning on the demo data

On a synthetic 5,000-row churn CSV (8 columns, binary target), the search picked `max_depth=12`, `max_features=None`, `min_samples_leaf=1`, `n_estimators=120`. The search score was 0.7519 +/- 0.0115 (weighted F1 on the inner folds - a tuning score, not the model's performance). The held-out cross-validated metrics were accuracy 0.7728 +/- 0.0114, weighted F1 0.7563 +/- 0.0109 and ROC-AUC 0.8002 +/- 0.0170.

The parameters move with the data, so a different CSV will pick different settings; the page always shows the ones its own folds chose.

## Stack

Python 3.11, Streamlit, pandas, scikit-learn, SHAP, matplotlib and seaborn for the heatmap, pytest for the tests. No external services and no API keys.

## Run locally

```bash
git clone https://github.com/Amar2118/Deep_Insight.git
cd Deep_Insight
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Then open http://localhost:8501 and upload a CSV.

## Tests

```bash
pytest -q
```

23 tests, all on small synthetic DataFrames built inside the test, so no data file is needed and nothing is downloaded. They cover:

- `tests/test_data_ingest.py` - column-name cleaning (padding, byte-order mark, colliding names), numeric coercion of `"$1,200"`-style strings, blanks becoming missing, text columns staying text, bad input rejected.
- `tests/test_hypotheses.py` - each of the three rules firing and not firing, the "nothing crossed the thresholds" fallback, and the cap on how many hypotheses come back.
- `tests/test_modeling.py` - task-type detection for classification and regression, an end-to-end classification fit and an end-to-end regression fit checking the metrics come back as numbers in range, the fold count dropping on a tiny table, and a table too small to cross-validate being rejected.
- `tests/test_modeling.py` (tuning) - the winning parameters come from the declared grid for both task types, the reported accuracy equals a manual rebuild of each fold's held-out score rather than the search's score, the search score is kept separate, a tiny table still tunes and trains, and the candidate count shrinks as the table grows.

## Project layout

```
app.py                          Streamlit UI and the four sections
deepinsight/data_ingest.py      CSV loading, column-name cleaning, numeric coercion
deepinsight/eda.py              Summary table and correlation heatmap as a base64 PNG
deepinsight/modeling.py         Preprocessing, 5-fold cross-validation, metrics, SHAP
deepinsight/hypotheses.py       Rule-based hypotheses
tests/                          pytest suite
conftest.py                     Lets pytest import the package from the repo root
requirements.txt
```

## Limitations

- Tuning is a small random sample of a small grid, not an exhaustive search, and on tables over 1,000 rows the search sees a 1,000-row sample of each training fold. The settings are good, not provably optimal.
- Cross-validation makes the score trustworthy for the data at hand, but the numbers still move with the dataset, the fold split and the random seed, and the spread across folds is the honest measure of that.
- The classification/regression call is a heuristic. A numeric column with 10 or fewer distinct values, such as a rating, is treated as classification.
- Class labels are label-encoded for training, so predictions are never mapped back to the original names.
- The hypotheses use fixed thresholds, not statistical tests. There are no p-values, and "strongly correlated" means |r| >= 0.4, not that the correlation is significant.
- A text column with many distinct values, such as an ID, is one-hot encoded into one column per value. The feature matrix, and SHAP, get very wide on that kind of data.
- Metrics describe the uploaded CSV only. Nothing here validates on data the model has not seen outside that file.
