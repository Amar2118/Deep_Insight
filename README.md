# DeepInsight

A Streamlit app that takes a CSV it has never seen and does a first pass on it: summary statistics, a correlation heatmap, plain-English hypotheses, and a RandomForest model explained with SHAP.

## What it does

Upload a CSV in the sidebar and pick the column to predict. The app defaults to the last column and runs four sections:

1. A sample of the uploaded data.
2. Automated EDA: `describe()` for every column, plus a correlation heatmap of the numeric ones.
3. Hypotheses written as sentences by simple rules (below).
4. A trained model with its metrics, and the top 10 features ranked by mean absolute SHAP value.

No column names are hardcoded anywhere, so it runs on any table.

## How it works

- **Hypotheses** (`nlp_hypothesis.py`) are rule-based, not an LLM. Three rules fire: for a two-value target, any numeric column whose group means differ by more than 10%; any numeric pair correlated at |r| >= 0.4; any numeric column with skew beyond +/-1.5. It returns up to five, or one line saying nothing crossed the thresholds.
- **Task type** (`modeling.py`) is guessed from the target column: a text or category column, or one with 10 or fewer distinct values, means classification; otherwise regression. Categorical features are one-hot encoded and missing numerics filled with the column median.
- **Model** is a RandomForest with 100 trees on an 80/20 split. Classification reports accuracy, weighted F1 and ROC-AUC; regression reports R2 and RMSE.
- **Explanations** come from `shap.TreeExplainer` on the test split, averaged into a mean |SHAP| ranking.

## Stack

Python 3.11, Streamlit, pandas, scikit-learn, SHAP, matplotlib and seaborn for the heatmap. No external services and no API keys.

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

## Project layout

```
app.py                          Streamlit UI and the four sections
deepinsight/data_ingest.py      CSV loading, column-name cleaning, numeric coercion
deepinsight/eda.py              Summary table and correlation heatmap as a base64 PNG
deepinsight/modeling.py         Preprocessing, training, metrics, SHAP
deepinsight/nlp_hypothesis.py   Rule-based hypotheses
requirements.txt
model_rf.joblib                 Model artifact from an earlier training run (6 MB)
```

## Limitations

- The model is always a default RandomForest: no tuning, no cross-validation, one split, so metrics move with the seed and the dataset size.
- The classification/regression call is a heuristic. A numeric column with 10 or fewer distinct values, such as a rating, is treated as classification.
- Class labels are label-encoded, so predictions are never mapped back to the original names.
- The hypotheses use fixed thresholds, not statistical tests. There are no p-values.
- `data_ingest.py` is written but not called by `app.py`, which reads the CSV directly. `plotly` and `nltk` are in `requirements.txt` but unused.
- Training writes `model_rf.joblib` into the working directory. An earlier artifact and `__pycache__` are committed to the repo.
- No tests.
