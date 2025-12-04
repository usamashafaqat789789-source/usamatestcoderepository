# app.py
"""
Streamlit app for Software Project Cost Overrun Prediction

Features:
- Load saved artifacts: preprocessor.joblib, kbin_discretizer.joblib (optional), xgb_classifier_best_model.joblib
- Load sample dataset (software_project_overrun_dataset.csv) or user-uploaded CSV
- Show data preview and basic stats
- Run predictions and display predicted counts and probabilities
- Show global SHAP feature importance (mean absolute SHAP) and permutation importance
- (Local SHAP removed)
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns
import shap
from sklearn.inspection import permutation_importance
from sklearn.preprocessing import OneHotEncoder
from io import StringIO

st.set_page_config(page_title="Software Project Overrun Predictor", layout="wide")

st.title("Software Project Cost Overrun — Predictive Dashboard")
st.write("Upload a project dataset or use the sample data. The app predicts whether each project will **overrun** (>10%) the planned budget and provides model explainability (SHAP).")

# ---------------------------
# Sidebar: artifact loading
# ---------------------------
st.sidebar.header("Model & Data Artifacts")

col1, col2 = st.sidebar.columns(2)

with col1:
    preprocessor_path = st.text_input("Preprocessor file", value="preprocessor.joblib")
with col2:
    model_path = st.text_input("Model file", value="xgb_classifier_best_model.joblib")

kbin_path = st.sidebar.text_input("KBinsDiscretizer (optional)", value="kbin_discretizer.joblib")

# Check existence and load
@st.cache_resource
def load_artifacts(preproc_fn, model_fn, kbin_fn=None):
    artifacts = {}
    if os.path.exists(preproc_fn):
        artifacts['preprocessor'] = joblib.load(preproc_fn)
    else:
        artifacts['preprocessor'] = None

    if os.path.exists(model_fn):
        artifacts['model'] = joblib.load(model_fn)
    else:
        artifacts['model'] = None

    if kbin_fn and os.path.exists(kbin_fn):
        artifacts['kbin'] = joblib.load(kbin_fn)
    else:
        artifacts['kbin'] = None

    return artifacts

artifacts = load_artifacts(preprocessor_path, model_path, kbin_path)

if artifacts['preprocessor'] is None:
    st.sidebar.error(f"Preprocessor file not found at '{preprocessor_path}'. Please upload it or correct the path.")
else:
    st.sidebar.success("Preprocessor loaded.")

if artifacts['model'] is None:
    st.sidebar.error(f"Model file not found at '{model_path}'. Please upload it or correct the path.")
else:
    st.sidebar.success("Model loaded.")

if kbin_path and artifacts.get('kbin') is not None:
    st.sidebar.success("KBins loaded (optional).")

# ---------------------------
# Data loading: sample or upload
# ---------------------------
st.header("1. Load Data")
use_sample = st.checkbox("Use sample dataset (software_project_overrun_dataset.csv)", value=True)

uploaded_file = st.file_uploader("Or upload a CSV file with project records (same columns as sample)", type=["csv"])

@st.cache_data
def load_sample_csv():
    sample = None
    if os.path.exists("software_project_overrun_dataset.csv"):
        sample = pd.read_csv("software_project_overrun_dataset.csv")
    return sample

if use_sample:
    df = load_sample_csv()
    if df is None:
        st.error("Sample CSV 'software_project_overrun_dataset.csv' not found in app folder. Upload it or disable sample option.")
        st.stop()
else:
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
        except Exception as e:
            st.error("Error reading uploaded file: " + str(e))
            st.stop()
    else:
        st.info("Upload a CSV or check 'Use sample dataset' to proceed.")
        st.stop()

st.success(f"Data loaded. Shape: {df.shape}")
st.subheader("Dataset preview")
st.dataframe(df.head(10))

# ---------------------------
# Basic data checks & summary
# ---------------------------
st.header("2. Data Summary")
with st.expander("View data types and missing values"):
    dtypes = pd.DataFrame({"dtype": df.dtypes, "missing": df.isna().sum(), "unique": df.nunique()})
    st.dataframe(dtypes)

# ---------------------------
# Preprocess and predict
# ---------------------------
st.header("3. Preprocess & Predict")

if artifacts['preprocessor'] is None or artifacts['model'] is None:
    st.error("Cannot preprocess or predict without preprocessor and model loaded.")
    st.stop()

preprocessor = artifacts['preprocessor']
model = artifacts['model']

def get_feature_names_from_preprocessor(preproc):
    feature_names = []
    try:
        for name, trans, cols in preproc.transformers_:
            if name == 'num':
                feature_names.extend(list(cols))
            elif name == 'cat':
                if hasattr(trans, 'named_steps') and 'onehot' in trans.named_steps:
                    ohe = trans.named_steps['onehot']
                elif hasattr(trans, 'categories_'):
                    ohe = trans
                else:
                    ohe = None
                if ohe is not None:
                    cats = ohe.get_feature_names_out(cols)
                    feature_names.extend(list(cats))
                else:
                    feature_names.extend(list(cols))
            else:
                if isinstance(cols, (list, tuple, np.ndarray)):
                    feature_names.extend(list(cols))
    except:
        try:
            feature_names = list(preproc.feature_names_in_)
        except:
            feature_names = []
    return feature_names

feature_names = get_feature_names_from_preprocessor(preprocessor)
if len(feature_names) == 0:
    st.warning("Could not infer transformed feature names from the preprocessor. SHAP feature names may be generic.")
else:
    st.info(f"Inferred {len(feature_names)} transformed feature names for SHAP/importance.")

X_raw = df.copy()

expected_input_cols = getattr(preprocessor, "feature_names_in_", None)
if expected_input_cols is not None:
    missing = [c for c in expected_input_cols if c not in X_raw.columns]
    if missing:
        st.warning(f"Preprocessor expects columns not present in the uploaded data: {missing}. The preprocessor may fail.")

try:
    X_enc = preprocessor.transform(X_raw)
except Exception as e:
    st.error("Error during preprocessing. Check that the uploaded CSV contains the same columns used to fit the preprocessor. Error: " + str(e))
    st.stop()

# Predictions
st.subheader("Predictions on data")
probas = None
try:
    probas = model.predict_proba(X_enc)[:,1]
    preds = model.predict(X_enc)
except:
    preds = model.predict(X_enc)

df_out = X_raw.copy()
df_out['predicted_overrun'] = preds
if probas is not None:
    df_out['prob_overrun'] = probas

counts = df_out['predicted_overrun'].value_counts().rename(index={0:"No Overrun", 1:"Overrun"})
st.write("Predicted counts:")
st.bar_chart(counts)

with st.expander("Show predictions (first 50 rows)"):
    st.dataframe(df_out.head(50))

# ---------------------------
# Global interpretability
# ---------------------------
st.header("4. Global Feature Importance")

colA, colB = st.columns(2)

# Permutation Importance
with colA:
    st.subheader("Permutation Importance (test subset)")
    try:
        sample_idx = np.random.choice(range(X_enc.shape[0]), size=min(300, X_enc.shape[0]), replace=False)
        perm_res = permutation_importance(
            model, X_enc[sample_idx], df_out['predicted_overrun'].values[sample_idx],
            n_repeats=10, random_state=42, n_jobs=1)

        perm_mean = perm_res.importances_mean
        names = feature_names if len(feature_names)==X_enc.shape[1] else [f"f{i}" for i in range(X_enc.shape[1])]
        perm_df = pd.DataFrame({"feature": names, "importance": perm_mean}).sort_values("importance", ascending=False).head(20)

        fig, ax = plt.subplots(figsize=(6,5))
        sns.barplot(x="importance", y="feature", data=perm_df, ax=ax)
        ax.set_title("Top 20 Permutation Importances")
        st.pyplot(fig)
    except Exception as e:
        st.warning("Permutation importance failed: " + str(e))

# SHAP Global
with colB:
    st.subheader("SHAP Mean |SHAP value| (global)")
    try:
        explainer = shap.TreeExplainer(model)
        background = shap.sample(X_enc, min(200, X_enc.shape[0]), random_state=42)
        shap_vals = explainer.shap_values(background)

        if isinstance(shap_vals, list):
            shap_arr = np.abs(shap_vals[1]).mean(axis=0)
        else:
            shap_arr = np.abs(shap_vals).mean(axis=0)

        names = feature_names if len(feature_names)==X_enc.shape[1] else [f"f{i}" for i in range(X_enc.shape[1])]
        shap_df = pd.DataFrame({"feature": names, "mean_abs_shap": shap_arr}).sort_values("mean_abs_shap", ascending=False).head(20)

        fig2, ax2 = plt.subplots(figsize=(6,5))
        sns.barplot(x="mean_abs_shap", y="feature", data=shap_df, ax=ax2)
        ax2.set_title("Top 20 mean |SHAP value|")
        st.pyplot(fig2)
    except Exception as e:
        st.warning("SHAP global importance failed: " + str(e))

# ---------------------------
# Download predictions
# ---------------------------
st.header("5. Download predicted results")
csv = df_out.to_csv(index=False)
st.download_button("Download predictions as CSV", csv, "predictions_with_overrun.csv", "text/csv")

st.markdown("---")
st.caption("App created to support MSc project: Predicting cost overruns in software projects. Ensure preprocessor and model were fit on compatible columns before use.")
