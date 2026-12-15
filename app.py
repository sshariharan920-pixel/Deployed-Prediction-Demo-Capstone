import streamlit as st
import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

st.set_page_config(page_title="Customer Churn Prediction Demo", page_icon="📊", layout="wide")
st.title("Customer Churn Prediction – Deployed Demo")
st.write("Upload a labeled customer dataset to train a model, review its performance, and predict churn for new customer records.")
st.info("Demo note: Use the same approved dataset and target definition as your earlier project tasks. Do not upload confidential or personally identifiable customer data.")

@st.cache_data
def read_csv(file):
    return pd.read_csv(file)

train_file = st.file_uploader("1. Upload training dataset (CSV)", type=["csv"], key="train")
if train_file is not None:
    try:
        data = read_csv(train_file)
        st.subheader("Dataset preview")
        st.dataframe(data.head(10), use_container_width=True)
        target = st.selectbox("Select the target column", options=list(data.columns))
        if st.button("Train prediction model", type="primary"):
            clean = data.dropna(subset=[target]).copy()
            X = clean.drop(columns=[target])
            y_raw = clean[target]
            if y_raw.nunique() != 2:
                st.error("This demo currently supports binary classification targets only (two classes).")
                st.stop()
            if y_raw.dtype == "object" or str(y_raw.dtype) == "category":
                labels = sorted(y_raw.astype(str).str.strip().unique())
                y = y_raw.astype(str).str.strip().map({labels[0]: 0, labels[1]: 1})
                st.caption(f"Positive class used for metrics: {labels[1]}")
            else:
                labels = sorted(y_raw.unique().tolist())
                y = y_raw.map({labels[0]: 0, labels[1]: 1})
                st.caption(f"Positive class used for metrics: {labels[1]}")
            id_cols = [c for c in X.columns if c.lower() in {"customerid", "customer_id", "id"}]
            X = X.drop(columns=id_cols)
            numeric = X.select_dtypes(include=["number", "bool"]).columns.tolist()
            categorical = [c for c in X.columns if c not in numeric]
            transformers = []
            if numeric:
                transformers.append(("num", Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scale", StandardScaler())
                ]), numeric))
            if categorical:
                transformers.append(("cat", Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore"))
                ]), categorical))
            preprocess = ColumnTransformer(transformers)
            model = Pipeline([
                ("preprocess", preprocess),
                ("classifier", RandomForestClassifier(n_estimators=200, random_state=42,
                                                      class_weight="balanced"))
            ])
            try:
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=0.2, random_state=42, stratify=y)
            except ValueError:
                st.error("The dataset needs enough examples in each target class for a stratified train/test split.")
                st.stop()
            model.fit(X_train, y_train)
            pred = model.predict(X_test)
            try:
                auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
            except Exception:
                auc = float("nan")
            st.session_state["model"] = model
            st.session_state["feature_columns"] = list(X.columns)
            st.session_state["target_name"] = target
            st.session_state["labels"] = labels
            st.session_state["positive_label"] = labels[1]
            st.session_state["metrics"] = {
                "Accuracy": accuracy_score(y_test, pred),
                "Precision": precision_score(y_test, pred, zero_division=0),
                "Recall": recall_score(y_test, pred, zero_division=0),
                "F1 score": f1_score(y_test, pred, zero_division=0),
                "ROC-AUC": auc
            }
            st.success("Model trained successfully!")
    except Exception as exc:
        st.error(f"Could not read or process this file: {exc}")

if "model" in st.session_state:
    st.divider()
    st.subheader("2. Model evaluation")
    metrics = st.session_state["metrics"]
    cols = st.columns(len(metrics))
    for col, (name, value) in zip(cols, metrics.items()):
        col.metric(name, "N/A" if pd.isna(value) else f"{value:.3f}")
    st.caption("Metrics are calculated on a held-out test split. They will vary with the dataset.")

    st.subheader("3. Predict new customers")
    pred_file = st.file_uploader("Upload new customer records as CSV (same feature columns; target column not required)", type=["csv"], key="predict")
    if pred_file is not None:
        try:
            new_data = read_csv(pred_file)
            missing = [c for c in st.session_state["feature_columns"] if c not in new_data.columns]
            if missing:
                st.error(f"Missing required feature columns: {missing}")
            else:
                new_X = new_data[st.session_state["feature_columns"]]
                predictions = st.session_state["model"].predict(new_X)
                probabilities = st.session_state["model"].predict_proba(new_X)[:, 1]
                result = new_data.copy()
                labels = st.session_state["labels"]
                result["Predicted_" + st.session_state["target_name"]] = [
                    labels[int(p)] for p in predictions]
                result["Probability_of_" + st.session_state["positive_label"]] = probabilities.round(4)
                st.dataframe(result, use_container_width=True)
                st.download_button("Download prediction results (CSV)",
                    data=result.to_csv(index=False).encode("utf-8"),
                    file_name="churn_predictions.csv", mime="text/csv")
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")
else:
    st.markdown("### How to use")
    st.markdown("1. Upload a CSV containing customer features and a binary churn target.\\n2. Select the target column and train the model.\\n3. Review evaluation metrics.\\n4. Upload a second CSV with matching feature columns to generate predictions.\\n5. Download the prediction results.")
    st.caption("A small synthetic example dataset is included in the GitHub repository for testing the interface.")
