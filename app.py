import streamlit as st
import numpy as np
import pandas as pd

from deepinsight.nlp_hypothesis import suggest_hypotheses_from_df
from deepinsight.eda import summary_stats, corr_heatmap_png
from deepinsight.modeling import train_model

st.set_page_config(page_title='DeepInsight Prototype', layout='wide')
st.title('DeepInsight — Automated Discovery')

# --- Sidebar: CSV File Upload & Config ---
st.sidebar.header('Upload Dataset')
uploaded_file = st.sidebar.file_uploader('Upload your CSV file', type=['csv'])

if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)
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

        # 3. NLP Hypothesis
        st.header('3. NLP Hypothesis (rule-based stub)')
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
                    st.write('**Metrics:**', res['metrics'])
                    
                    # SHAP extraction logic
                    shap_vals = res['shap_values']

                    if hasattr(shap_vals, 'values'):
                        shap_vals = shap_vals.values

                    if isinstance(shap_vals, list):
                        shap_vals = shap_vals[1] if len(shap_vals) > 1 else shap_vals[0]

                    if isinstance(shap_vals, np.ndarray) and shap_vals.ndim == 3:
                        shap_vals = shap_vals[:, :, 1]

                    mean_abs_shap = np.abs(shap_vals).mean(axis=0)

                    feature_names = (
                        res['X_test'].columns 
                        if isinstance(res['X_test'], pd.DataFrame) 
                        else [f"Feature {i}" for i in range(len(mean_abs_shap))]
                    )

                    feat_imp = sorted(zip(feature_names, mean_abs_shap), key=lambda x: x[1], reverse=True)
                    
                    st.write('**Top features by mean |SHAP|:**')
                    st.table(pd.DataFrame(feat_imp[:10], columns=['Feature', 'Mean |SHAP|']))
                except Exception as e:
                    st.error(f"Training failed: {e}")

    except Exception as e:
        st.sidebar.error(f"Error reading CSV: {e}")
else:
    st.info("👈 Please upload a CSV file in the sidebar to start analyzing.")
    