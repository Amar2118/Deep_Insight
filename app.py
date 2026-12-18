import streamlit as st
import numpy as np
import pandas as pd

from deepinsight.hypotheses import suggest_hypotheses_from_df
from deepinsight.data_ingest import load_dataset
from deepinsight.eda import summary_stats, corr_heatmap_png
from deepinsight.modeling import train_model

st.set_page_config(page_title='DeepInsight Prototype', layout='wide')
st.title('DeepInsight — Automated Discovery')

# --- Sidebar: CSV File Upload & Config ---
st.sidebar.header('Upload Dataset')
uploaded_file = st.sidebar.file_uploader('Upload your CSV file', type=['csv'])

if uploaded_file is not None:
    try:
        df = load_dataset(uploaded_file)
        st.sidebar.success('File loaded successfully!')
        st.sidebar.write(f"**Shape:** {df.shape[0]} rows, {df.shape[1]} columns")

        # Select target column early so all modules can use it
        target_column = st.sidebar.selectbox(
            'Select Target Column (label to predict):',
            options=df.columns.tolist(),
            index=len(df.columns) - 1
        )

        # 1. Dataset Sample
        st.header('1. Dataset Sample')
        st.dataframe(df.head())

        # 2. Automated EDA
        st.header('2. Automated EDA')
        st.write(summary_stats(df))
        
        numeric_df = df.select_dtypes(include=['number'])
        if numeric_df.shape[1] > 1:
            img_b64 = corr_heatmap_png(numeric_df)
            st.image(f"data:image/png;base64,{img_b64}")
        else:
            st.info("Not enough numeric columns to generate a correlation heatmap.")

        # 3. Hypotheses (fixed rules, no NLP)
        st.header('3. Hypotheses (rule-based)')
        hyps = suggest_hypotheses_from_df(df, target_col=target_column)
        for i, h in enumerate(hyps, 1):
            st.markdown(f"**H{i}.** {h}")

        # 4. Train Model & Explain
        st.header('4. Train Model & Explain')
        if st.button('Train Model'):
            with st.spinner('Training...'):
                try:
                    res = train_model(df, target_col=target_column)
                    st.success(f"Model trained successfully ({res.get('task_type', 'Model')})")
                    st.write('**Metrics**')
                    metrics_table = pd.DataFrame({
                        'Metric': list(res['metrics'].keys()),
                        'Mean': [score['mean'] for score in res['metrics'].values()],
                        'Std. dev. across folds': [score['std'] for score in res['metrics'].values()],
                    })
                    st.table(metrics_table.style.format({'Mean': '{:.4f}', 'Std. dev. across folds': '{:.4f}'}))
                    st.caption(
                        f"{res['n_splits']}-fold cross-validation on {res['n_samples']} rows. "
                        f"Each metric is the mean across folds; the last column is the spread between them."
                    )

                    # Tuning detail: the parameters each fold's search chose, and
                    # the search's own score, which is not the model's performance.
                    tuning = res['search']
                    params_text = ', '.join(
                        f"{name}={value}" for name, value in res['best_params'].items()
                    )
                    st.caption(
                        f"Tuned with RandomizedSearchCV inside each fold: {tuning['n_iter']} candidates x "
                        f"{tuning['inner_folds']} inner folds, on up to {tuning['sample_rows']:,} rows per fold. "
                        f"Chosen parameters: {params_text}. "
                        f"Search score {tuning['score']['mean']:.4f} +/- {tuning['score']['std']:.4f} "
                        f"({tuning['metric']}, inner folds only - a tuning score, not the model's performance)."
                    )

                    # SHAP values come from each fold's held-out rows only
                    mean_abs_shap = np.abs(res['shap_values']).mean(axis=0)
                    feat_imp = sorted(
                        zip(res['feature_names'], mean_abs_shap),
                        key=lambda x: x[1],
                        reverse=True
                    )

                    st.write('**Top features by mean |SHAP| (held-out rows):**')
                    st.table(pd.DataFrame(feat_imp[:10], columns=['Feature', 'Mean |SHAP|']))
                except Exception as e:
                    st.error(f"Training failed: {e}")

    except Exception as e:
        st.sidebar.error(f"Error reading CSV: {e}")
else:
    st.info("👈 Please upload a CSV file in the sidebar to start analyzing.")
