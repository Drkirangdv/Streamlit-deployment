import json
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

from train_model import CATEGORICAL_FEATURES, FEATURES, NUMERIC_FEATURES, train
from scripts.generate_sample_data import generate_customer_churn_data


DATA_PATH = Path("data/customer_churn_sample.csv")
MODEL_DIR = Path("models")
MODEL_PATH = MODEL_DIR / "churn_model.joblib"
METRICS_PATH = MODEL_DIR / "metrics.json"


st.set_page_config(page_title="Customer Churn ML App", page_icon=":bar_chart:", layout="wide")


def ensure_artifacts() -> None:
    if not DATA_PATH.exists():
        DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        generate_customer_churn_data(rows=2000).to_csv(DATA_PATH, index=False)
    if not MODEL_PATH.exists() or not METRICS_PATH.exists():
        train(DATA_PATH, MODEL_DIR)


@st.cache_resource
def load_model():
    ensure_artifacts()
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_data() -> pd.DataFrame:
    ensure_artifacts()
    return pd.read_csv(DATA_PATH)


@st.cache_data
def load_metrics() -> dict:
    ensure_artifacts()
    with METRICS_PATH.open("r", encoding="utf-8") as file:
        return json.load(file)


def prediction_label(probability: float) -> str:
    return "Likely to churn" if probability >= 0.5 else "Likely to stay"


def build_single_input(data: pd.DataFrame) -> pd.DataFrame:
    st.subheader("Customer Inputs")
    left, middle, right = st.columns(3)

    with left:
        tenure = st.slider("Tenure in months", 1, 72, 12)
        monthly_charges = st.slider("Monthly charges", 18.0, 125.0, 79.0, step=1.0)
        total_charges = st.number_input("Total charges", min_value=20.0, value=float(monthly_charges * tenure), step=25.0)
        senior_citizen = st.selectbox("Senior citizen", [0, 1], format_func=lambda value: "Yes" if value else "No")

    with middle:
        partner = st.selectbox("Partner", sorted(data["partner"].unique()))
        dependents = st.selectbox("Dependents", sorted(data["dependents"].unique()))
        contract_type = st.selectbox("Contract type", sorted(data["contract_type"].unique()))
        internet_service = st.selectbox("Internet service", sorted(data["internet_service"].unique()))

    with right:
        payment_method = st.selectbox("Payment method", sorted(data["payment_method"].unique()))
        online_security = st.selectbox("Online security", sorted(data["online_security"].unique()))
        tech_support = st.selectbox("Tech support", sorted(data["tech_support"].unique()))

    return pd.DataFrame(
        [
            {
                "tenure": tenure,
                "monthly_charges": monthly_charges,
                "total_charges": total_charges,
                "senior_citizen": senior_citizen,
                "partner": partner,
                "dependents": dependents,
                "contract_type": contract_type,
                "internet_service": internet_service,
                "payment_method": payment_method,
                "online_security": online_security,
                "tech_support": tech_support,
            }
        ]
    )


def show_overview(data: pd.DataFrame, metrics: dict) -> None:
    st.subheader("Model Overview")
    metric_cols = st.columns(4)
    metric_cols[0].metric("Rows", f"{metrics['rows']:,}")
    metric_cols[1].metric("Accuracy", f"{metrics['accuracy']:.1%}")
    metric_cols[2].metric("ROC AUC", f"{metrics['roc_auc']:.1%}")
    metric_cols[3].metric("Churn Rate", f"{data['churn'].mean():.1%}")

    chart_cols = st.columns(2)
    with chart_cols[0]:
        contract_chart = data.groupby(["contract_type", "churn"], as_index=False).size()
        fig = px.bar(
            contract_chart,
            x="contract_type",
            y="size",
            color="churn",
            barmode="group",
            labels={"size": "Customers", "contract_type": "Contract", "churn": "Churn"},
        )
        st.plotly_chart(fig, use_container_width=True)

    with chart_cols[1]:
        fig = px.histogram(
            data,
            x="tenure",
            color="churn",
            nbins=24,
            labels={"tenure": "Tenure in months", "churn": "Churn"},
        )
        st.plotly_chart(fig, use_container_width=True)


def run_single_prediction(model, data: pd.DataFrame) -> None:
    customer = build_single_input(data)
    probability = float(model.predict_proba(customer[FEATURES])[:, 1][0])
    prediction = int(probability >= 0.5)

    st.subheader("Prediction")
    cols = st.columns(3)
    cols[0].metric("Churn Probability", f"{probability:.1%}")
    cols[1].metric("Prediction", "Churn" if prediction else "Stay")
    cols[2].metric("Confidence", f"{max(probability, 1 - probability):.1%}")
    st.progress(probability)
    st.info(prediction_label(probability))


def run_batch_prediction(model) -> None:
    st.subheader("Batch Prediction")
    uploaded_file = st.file_uploader("Upload customers CSV", type=["csv"])
    if uploaded_file is None:
        st.caption("Use the sample file format from data/customer_churn_sample.csv without the churn column.")
        return

    batch = pd.read_csv(uploaded_file)
    missing_columns = sorted(set(FEATURES) - set(batch.columns))
    if missing_columns:
        st.error(f"Missing required columns: {missing_columns}")
        return

    scored = batch.copy()
    scored["churn_probability"] = model.predict_proba(batch[FEATURES])[:, 1]
    scored["churn_prediction"] = (scored["churn_probability"] >= 0.5).astype(int)

    st.dataframe(scored, use_container_width=True)
    st.download_button(
        "Download predictions",
        data=scored.to_csv(index=False),
        file_name="churn_predictions.csv",
        mime="text/csv",
    )


def main() -> None:
    model = load_model()
    data = load_data()
    metrics = load_metrics()

    st.title("Customer Churn Prediction")
    st.caption("End-to-end ML app with generated data, scikit-learn training, Streamlit inference, and Docker deployment.")

    tab_overview, tab_single, tab_batch, tab_data = st.tabs(
        ["Overview", "Single Prediction", "Batch Prediction", "Sample Data"]
    )

    with tab_overview:
        show_overview(data, metrics)

    with tab_single:
        run_single_prediction(model, data)

    with tab_batch:
        run_batch_prediction(model)

    with tab_data:
        st.subheader("Generated Sample Dataset")
        st.dataframe(data.head(100), use_container_width=True)
        st.download_button(
            "Download sample CSV",
            data=data.to_csv(index=False),
            file_name="customer_churn_sample.csv",
            mime="text/csv",
        )
        with st.expander("Required feature columns"):
            st.write({"numeric": NUMERIC_FEATURES, "categorical": CATEGORICAL_FEATURES})


if __name__ == "__main__":
    main()
