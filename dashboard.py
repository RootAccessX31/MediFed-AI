
import os
import requests
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="MediFed AI",
    page_icon="🏥",
    layout="wide"
)

st.title("🏥 MediFed AI")
st.subheader("Federated Healthcare Intelligence Platform")

st.caption(
    "Federated learning demonstration using synthetic datasets. "
    "Not validated for clinical use."
)


# ==========================================
# 2. CONFIGURATION
# ==========================================

COORDINATOR_URL = "http://127.0.0.1:8001"

HOSPITALS = [
    "Hospital_A",
    "Hospital_B",
    "Hospital_C"
]

HISTORY_FILE = "experiments/network_federated_rounds.csv"

MODEL_FILE = "models/network_iterative_global_model.npz"


# ==========================================
# 3. SIDEBAR
# ==========================================

st.sidebar.title("MediFed AI")

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Hospital Network",
        "Training Analytics",
        "Global Model",
        "Reports"
    ]
)

st.sidebar.divider()

st.sidebar.caption("Federated Learning System")

if st.sidebar.button("Refresh Dashboard"):
    st.rerun()


# ==========================================
# 4. LOAD TRAINING HISTORY
# ==========================================

if os.path.exists(HISTORY_FILE):

    history = pd.read_csv(HISTORY_FILE)

else:

    history = pd.DataFrame()


# ==========================================
# 5. LOAD GLOBAL MODEL
# ==========================================

model_available = os.path.exists(MODEL_FILE)

if model_available:

    model = np.load(MODEL_FILE)

    weights = model["weights"]
    bias = float(model["bias"])

else:

    weights = np.array([])
    bias = None


# ==========================================
# 6. LOAD HOSPITAL ACCURACY LOGS
# ==========================================

hospital_logs = {}

for hospital in HOSPITALS:

    path = f"experiments/{hospital}_network_accuracy.csv"

    if os.path.exists(path):

        hospital_logs[hospital] = pd.read_csv(path)


# ==========================================
# 7. READ LIVE COORDINATOR STATUS
# ==========================================

live_status = None
connection_error = None

try:

    response = requests.get(
        f"{COORDINATOR_URL}/",
        timeout=3
    )

    response.raise_for_status()

    live_status = response.json()

except requests.RequestException as error:

    connection_error = str(error)


# ==========================================
# 8. OVERVIEW PAGE
# ==========================================

if page == "Overview":

    st.header("System Overview")

    if live_status:

        st.success("Coordinator is online")

    else:

        st.warning(
            "Coordinator is offline or unreachable. "
            "Showing saved experiment data."
        )

    total_rounds = (
        len(history)
        if not history.empty
        else 0
    )

    participating = (
        int(history["Participating_Hospitals"].max())
        if not history.empty
        else 0
    )

    average_accuracy = (
        history["Weighted_Local_Accuracy"].mean() * 100
        if not history.empty
        else 0
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Hospitals",
        f"{participating}/3"
    )

    col2.metric(
        "Completed Rounds",
        f"{total_rounds}/10"
    )

    col3.metric(
        "Average Reported Local Accuracy",
        f"{average_accuracy:.2f}%"
    )

    col4.metric(
        "Global Model",
        "Available" if model_available else "Missing"
    )

    st.divider()

    st.subheader("Hospital Participation")

    participation_data = pd.DataFrame({
        "Hospital": HOSPITALS,
        "Participation": [
            "Submitted" if h in hospital_logs else "No local log"
            for h in HOSPITALS
        ]
    })

    st.dataframe(
        participation_data,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Federated Training Progress")

    if not history.empty:

        fig = px.line(
            history,
            x="Round",
            y="Weighted_Local_Accuracy",
            markers=True,
            title="Weighted Local Accuracy Across Rounds"
        )

        fig.update_yaxes(tickformat=".0%")

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    else:

        st.info("No network training history available yet.")


# ==========================================
# 9. HOSPITAL NETWORK PAGE
# ==========================================

elif page == "Hospital Network":

    st.header("Hospital Network")

    for hospital in HOSPITALS:

        st.subheader(hospital)

        if hospital in hospital_logs:

            data = hospital_logs[hospital]

            latest_accuracy = (
                data["Local_Accuracy"].iloc[-1] * 100
            )

            col1, col2 = st.columns(2)

            col1.metric(
                "Completed Local Rounds",
                len(data)
            )

            col2.metric(
                "Latest Local Accuracy",
                f"{latest_accuracy:.2f}%"
            )

            st.success("Training history found")

        else:

            st.warning("No hospital training history found")


# ==========================================
# 10. TRAINING ANALYTICS PAGE
# ==========================================

elif page == "Training Analytics":

    st.header("Training Analytics")

    if history.empty:

        st.warning("Training history not found.")

    else:

        st.subheader("Coordinator Training History")

        st.dataframe(
            history,
            use_container_width=True,
            hide_index=True
        )

        st.subheader("Hospital Accuracy by Round")

        accuracy_columns = [
            f"{hospital}_Accuracy"
            for hospital in HOSPITALS
        ]

        available_columns = [
            column for column in accuracy_columns
            if column in history.columns
        ]

        if available_columns:

            chart_data = history[
                ["Round"] + available_columns
            ].melt(
                id_vars="Round",
                var_name="Hospital",
                value_name="Accuracy"
            )

            chart_data["Hospital"] = (
                chart_data["Hospital"]
                .str.replace("_Accuracy", "", regex=False)
            )

            fig = px.line(
                chart_data,
                x="Round",
                y="Accuracy",
                color="Hospital",
                markers=True,
                title="Local Accuracy Across Federated Rounds"
            )

            fig.update_yaxes(tickformat=".0%")

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        st.subheader("Weighted Local Accuracy")

        fig2 = px.line(
            history,
            x="Round",
            y="Weighted_Local_Accuracy",
            markers=True
        )

        fig2.update_yaxes(tickformat=".0%")

        st.plotly_chart(
            fig2,
            use_container_width=True
        )


# ==========================================
# 11. GLOBAL MODEL PAGE
# ==========================================

elif page == "Global Model":

    st.header("Global Model Information")

    if model_available:

        st.success("Global model successfully loaded")

        col1, col2 = st.columns(2)

        col1.metric(
            "Number of Features",
            len(weights)
        )

        col2.metric(
            "Model Bias",
            round(bias, 5)
        )

        parameter_data = pd.DataFrame({
            "Feature": [
                f"Feature_{i+1}"
                for i in range(len(weights))
            ],
            "Weight": weights
        })

        st.subheader("Global Model Parameters")

        st.dataframe(
            parameter_data,
            use_container_width=True,
            hide_index=True
        )

        fig = px.bar(
            parameter_data,
            x="Feature",
            y="Weight",
            title="Global Model Weights"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    else:

        st.error("Global model file not found.")


# ==========================================
# 12. REPORTS PAGE
# ==========================================

elif page == "Reports":

    st.header("Download Reports")

    if not history.empty:

        st.download_button(
            "Download Federated Training History",
            history.to_csv(index=False),
            file_name="network_federated_rounds.csv",
            mime="text/csv"
        )

    for hospital, data in hospital_logs.items():

        st.download_button(
            f"Download {hospital} Accuracy",
            data.to_csv(index=False),
            file_name=f"{hospital}_network_accuracy.csv",
            mime="text/csv",
            key=f"download_{hospital}"
        )


# ==========================================
# 13. FOOTER
# ==========================================

st.divider()

st.caption(
    "MediFed AI | Federated Learning Demonstration | "
    "Synthetic Data Only"
)
