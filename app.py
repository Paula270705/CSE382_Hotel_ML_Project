import json
import os
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

from src.data.splitter import load_splits
from src.inference.m2_predict import predict_from_json


st.set_page_config(
    page_title="Hotel Booking ML System",
    page_icon="🏨",
    layout="wide"
)

OUTPUT = Path("outputs/milestone2")


@st.cache_data
def get_training_data():
    train, _, _ = load_splits("data/splits_m2", allow_test_unlock=False)
    if train is None or train.empty:
        raise ValueError("M2 training data is not available.")
    return train


@st.cache_data
def load_result_csv(relative_path):
    path = OUTPUT / relative_path
    if not path.exists():
        return None
    return pd.read_csv(path)


@st.cache_data
def load_result_json(relative_path):
    path = OUTPUT / relative_path
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def get_options(data, column):
    values = data[column].dropna().astype(str).unique().tolist()
    return sorted(values)


def show_dataframe(data, title=None):
    if title:
        st.markdown(f"#### {title}")
    if data is None or data.empty:
        st.info("No data available.")
    else:
        st.dataframe(data, width="stretch", hide_index=True)


def show_missing_file(label):
    st.warning(f"{label} is not available. Run the corresponding project workflow first.")


def show_overview(train_data):
    st.subheader("Dataset Overview")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Training Bookings", f"{len(train_data):,}")
    c2.metric("Features", f"{train_data.shape[1]:,}")
    c3.metric("Missing Values", f"{int(train_data.isna().sum().sum()):,}")
    c4.metric(
        "Duplicate Rows",
        f"{int(train_data.duplicated().sum()):,}"
    )

    st.markdown("#### Dataset Information")
    info = pd.DataFrame({
        "Column": train_data.columns,
        "Data Type": train_data.dtypes.astype(str).values,
        "Missing Values": train_data.isna().sum().values,
        "Missing Percentage": (
            train_data.isna().mean().values * 100
        ).round(2)
    })
    st.dataframe(info, width="stretch", hide_index=True)

    st.markdown("#### Descriptive Statistics")
    st.dataframe(
        train_data.describe(include="all").transpose(),
        width="stretch"
    )


def show_eda(train_data):
    st.subheader("Exploratory Data Analysis")

    if "ADR" in train_data.columns:
        adr = pd.to_numeric(train_data["ADR"], errors="coerce").dropna()
        st.markdown("#### Average Daily Rate (ADR)")
        if not adr.empty:
            adr_bins = pd.cut(adr, bins=20)
            adr_counts = adr_bins.value_counts().sort_index()
            adr_counts.index = adr_counts.index.astype(str)
            st.bar_chart(adr_counts)
            c1, c2, c3 = st.columns(3)
            c1.metric("Mean ADR", f"{adr.mean():.2f}")
            c2.metric("Median ADR", f"{adr.median():.2f}")
            c3.metric("Maximum ADR", f"{adr.max():.2f}")

    if "LeadTime" in train_data.columns:
        lead = pd.to_numeric(train_data["LeadTime"], errors="coerce").dropna()
        st.markdown("#### Lead Time Distribution")
        if not lead.empty:
            lead_bins = pd.cut(lead, bins=20)
            lead_counts = lead_bins.value_counts().sort_index()
            lead_counts.index = lead_counts.index.astype(str)
            st.bar_chart(lead_counts)

    if "IsCanceled" in train_data.columns:
        st.markdown("#### Booking Cancellation Distribution")
        cancellation = train_data["IsCanceled"].value_counts().reindex(
            [0, 1], fill_value=0
        )
        cancellation.index = ["Not Canceled", "Canceled"]
        st.bar_chart(cancellation)
        rate = float((train_data["IsCanceled"] == 1).mean() * 100)
        st.metric("Cancellation Rate", f"{rate:.2f}%")

    if "MarketSegment" in train_data.columns:
        st.markdown("#### Bookings by Market Segment")
        segment_counts = train_data["MarketSegment"].fillna(
            "Missing"
        ).value_counts()
        st.bar_chart(segment_counts)

    if "ArrivalDateMonth" in train_data.columns:
        st.markdown("#### Bookings by Arrival Month")
        month_counts = train_data["ArrivalDateMonth"].value_counts()
        month_order = [
            "January", "February", "March", "April", "May", "June",
            "July", "August", "September", "October", "November", "December"
        ]
        month_counts = month_counts.reindex(
            [m for m in month_order if m in month_counts.index]
        )
        st.bar_chart(month_counts)


def show_model_comparison():
    st.subheader("Baseline vs Tuned Models")

    results = load_result_csv("tables/tuning_validation_comparison.csv")
    if results is None:
        show_missing_file("Model comparison results")
        return

    task = st.selectbox(
        "Select Prediction Task",
        sorted(results["Task"].dropna().unique().tolist()),
        key="model_task"
    )
    filtered = results[results["Task"] == task].copy()

    if task == "Regression":
        columns = [
            "Model", "Stage", "CV_RMSE", "Val_MAE",
            "Val_RMSE", "Val_R2", "Best_Params"
        ]
        available = [c for c in columns if c in filtered.columns]
        show_dataframe(filtered[available], "Regression Validation Results")

        chart_data = filtered.pivot_table(
            index="Model", columns="Stage", values="Val_RMSE"
        )
        if not chart_data.empty:
            st.markdown("#### Validation RMSE (lower is better)")
            st.bar_chart(chart_data)

    else:
        columns = [
            "Model", "Stage", "CV_ROC_AUC", "Val_Accuracy",
            "Val_Precision", "Val_Recall", "Val_F1",
            "Val_ROC_AUC", "Val_PR_AUC", "Best_Params"
        ]
        available = [c for c in columns if c in filtered.columns]
        show_dataframe(filtered[available], "Classification Validation Results")

        chart_data = filtered.pivot_table(
            index="Model", columns="Stage", values="Val_ROC_AUC"
        )
        if not chart_data.empty:
            st.markdown("#### Validation ROC-AUC (higher is better)")
            st.bar_chart(chart_data)

    st.caption(
        "All displayed model comparisons use validation results. "
        "The locked test set is not used in this dashboard."
    )

    selected = load_result_json("selected_models.json")
    if selected:
        st.markdown("#### Selected Models")
        c1, c2 = st.columns(2)
        c1.metric("Selected Regression Model", selected.get("regression", "N/A"))
        c2.metric("Selected Classification Model", selected.get("classification", "N/A"))


def show_pca_lda():
    st.subheader("PCA and LDA Comparison")

    results = load_result_csv("tables/pca_lda_validation_comparison.csv")
    if results is None:
        show_missing_file("PCA/LDA comparison results")
        return

    task = st.selectbox(
        "Select Task",
        sorted(results["Task"].dropna().unique().tolist()),
        key="pca_task"
    )
    filtered = results[results["Task"] == task].copy()
    show_dataframe(filtered, "Validation Results")

    if task == "Regression" and "Val_RMSE" in filtered.columns:
        chart = filtered.pivot_table(
            index="Representation", columns="Model", values="Val_RMSE"
        )
        if not chart.empty:
            st.markdown("#### RMSE by Feature Representation (lower is better)")
            st.bar_chart(chart)

    elif task == "Classification" and "Val_ROC_AUC" in filtered.columns:
        chart = filtered.pivot_table(
            index="Representation", columns="Model", values="Val_ROC_AUC"
        )
        if not chart.empty:
            st.markdown("#### ROC-AUC by Feature Representation (higher is better)")
            st.bar_chart(chart)

    st.caption(
        "PCA/LDA comparisons are based on validation data. "
        "Original features are included as the reference representation."
    )


def show_clustering():
    st.subheader("Clustering Analysis")

    summary = load_result_json("clustering/clustering_summary.json")
    comparison = load_result_csv(
        "clustering/tables/clustering_algorithm_comparison.csv"
    )
    profiles = load_result_csv("clustering/tables/cluster_profiles.csv")
    sweep = load_result_csv("clustering/tables/kmeans_k_sweep.csv")

    if summary:
        c1, c2, c3 = st.columns(3)
        c1.metric("Selected Algorithm", summary.get("selected_algorithm", "N/A"))
        c2.metric("Selected k", summary.get("selected_k", "N/A"))
        c3.metric(
            "Training Rows",
            f"{summary.get('training_rows', 0):,}"
        )

    if comparison is not None:
        show_dataframe(comparison, "Clustering Algorithm Comparison")
        st.markdown("#### Silhouette Score (higher is better)")
        chart = comparison.set_index("Algorithm")[["Silhouette"]]
        st.bar_chart(chart)
    else:
        show_missing_file("Clustering comparison")

    if profiles is not None:
        show_dataframe(profiles, "Cluster Profiles")
        st.markdown("#### Cluster Sizes")
        size_chart = profiles.set_index("Cluster")[["Booking_Count"]]
        st.bar_chart(size_chart)
    else:
        show_missing_file("Cluster profiles")

    if sweep is not None:
        show_dataframe(sweep, "KMeans k Sweep")

    figure_path = OUTPUT / "clustering/figures/kmeans_clusters_pca.png"
    if figure_path.exists():
        st.markdown("#### KMeans Cluster Visualization")
        st.image(str(figure_path), width="stretch")

    st.warning(
        "Interpretation note: some clustering configurations produce very "
        "small clusters. A high Silhouette score alone does not guarantee "
        "useful or balanced customer segmentation."
    )

    st.markdown("#### Clustering Without Agent and Company")
    alternative = load_result_csv(
        "clustering_no_agent_company/tables/clustering_algorithm_comparison.csv"
    )
    if alternative is not None:
        show_dataframe(alternative, "Alternative Feature Set Comparison")

    alternative_figure = (
        OUTPUT / "clustering_no_agent_company/figures/kmeans_clusters_pca.png"
    )
    if alternative_figure.exists():
        st.image(str(alternative_figure), width="stretch")


def show_clustering_tuning():
    st.subheader("Clustering Hyperparameter Tuning")

    results = load_result_csv(
        "clustering_tuning/clustering_tuning_results.csv"
    )
    summary = load_result_csv(
        "clustering_tuning/clustering_tuning_summary.csv"
    )

    if results is None:
        show_missing_file("Clustering tuning results")
        return

    if summary is not None:
        show_dataframe(summary, "Best Silhouette Configuration per Algorithm")

    algorithms = sorted(results["Algorithm"].dropna().unique().tolist())
    selected_algorithm = st.selectbox(
        "Select Clustering Algorithm",
        algorithms,
        key="cluster_tune_algorithm"
    )

    filtered = results[
        results["Algorithm"] == selected_algorithm
    ].sort_values("Silhouette", ascending=False)

    columns = [
        "Parameters", "Num_Clusters", "Silhouette",
        "Davies_Bouldin", "Calinski_Harabasz",
        "Min_Cluster_Size", "Max_Cluster_Size",
        "Min_Cluster_Pct", "Max_Min_Size_Ratio",
        "Cluster_Sizes", "Runtime_Sec"
    ]
    show_dataframe(
        filtered[[c for c in columns if c in filtered.columns]],
        f"{selected_algorithm} Configurations"
    )

    chart = filtered.set_index("Parameters")[["Silhouette"]]
    st.markdown("#### Silhouette Across Configurations")
    st.bar_chart(chart)

    st.caption(
        "Configurations were evaluated on the same training sample "
        "(n=3000). Cluster balance should be considered alongside "
        "Silhouette, Davies-Bouldin, and Calinski-Harabasz scores."
    )


def show_prediction(train_data):
    st.subheader("Live Booking Prediction")
    st.caption(
        "Enter a new booking to predict its expected ADR and cancellation probability."
    )

    with st.form("booking_form"):
        st.markdown("#### 1. Booking Information")

        c1, c2, c3 = st.columns(3)

        with c1:
            lead_time = st.number_input("Lead Time (days)", 0, 629, 30)
            arrival_year = st.selectbox(
                "Arrival Year",
                sorted(train_data["ArrivalDateYear"].dropna().unique().tolist())
            )
            month_order = [
                "January", "February", "March", "April", "May", "June",
                "July", "August", "September", "October", "November", "December"
            ]
            available_months = set(get_options(train_data, "ArrivalDateMonth"))
            months = [m for m in month_order if m in available_months]
            arrival_month = st.selectbox("Arrival Month", months)
            arrival_week = st.number_input("Arrival Week Number", 1, 53, 20)
            arrival_day = st.number_input("Arrival Day", 1, 31, 15)

        with c2:
            weekend_nights = st.number_input("Weekend Nights", 0, 16, 1)
            week_nights = st.number_input("Week Nights", 0, 41, 2)
            adults = st.number_input("Adults", 0, 10, 2)
            children = st.number_input("Children", 0, 10, 0)
            babies = st.number_input("Babies", 0, 10, 0)

        with c3:
            meals = get_options(train_data, "Meal")
            meal = st.selectbox("Meal", meals)
            countries = get_options(train_data, "Country")
            country = st.selectbox("Country", countries)
            market_segments = get_options(train_data, "MarketSegment")
            market_segment = st.selectbox("Market Segment", market_segments)
            channels = get_options(train_data, "DistributionChannel")
            distribution_channel = st.selectbox(
                "Distribution Channel", channels
            )

        st.divider()
        st.markdown("#### 2. Guest and Booking History")

        c1, c2, c3 = st.columns(3)

        with c1:
            repeated_guest = st.selectbox("Is Repeated Guest?", [0, 1])
            previous_cancellations = st.number_input(
                "Previous Cancellations", 0, 21, 0
            )
            previous_bookings = st.number_input(
                "Previous Bookings Not Canceled", 0, 72, 0
            )

        with c2:
            room_types = get_options(train_data, "ReservedRoomType")
            room_type = st.selectbox("Reserved Room Type", room_types)
            deposits = get_options(train_data, "DepositType")
            deposit_type = st.selectbox("Deposit Type", deposits)
            customer_types = get_options(train_data, "CustomerType")
            customer_type = st.selectbox("Customer Type", customer_types)

        with c3:
            agent = st.number_input(
                "Agent ID (0 if none)", min_value=0, value=0, step=1
            )
            company = st.number_input(
                "Company ID (0 if none)", min_value=0, value=0, step=1
            )
            parking = st.number_input(
                "Required Car Parking Spaces", 0, 10, 0
            )
            special_requests = st.number_input(
                "Total Special Requests", 0, 10, 0
            )

        submitted = st.form_submit_button(
            "Predict Booking",
            type="primary",
            width="stretch"
        )

    if submitted:
        payload = {
            "LeadTime": int(lead_time),
            "ArrivalDateYear": int(arrival_year),
            "ArrivalDateMonth": arrival_month,
            "ArrivalDateWeekNumber": int(arrival_week),
            "ArrivalDateDayOfMonth": int(arrival_day),
            "StaysInWeekendNights": int(weekend_nights),
            "StaysInWeekNights": int(week_nights),
            "Adults": int(adults),
            "Children": int(children),
            "Babies": int(babies),
            "Meal": meal,
            "Country": country,
            "MarketSegment": market_segment,
            "DistributionChannel": distribution_channel,
            "IsRepeatedGuest": int(repeated_guest),
            "PreviousCancellations": int(previous_cancellations),
            "PreviousBookingsNotCanceled": int(previous_bookings),
            "ReservedRoomType": room_type,
            "DepositType": deposit_type,
            "Agent": "NULL" if int(agent) == 0 else str(int(agent)),
            "Company": "NULL" if int(company) == 0 else str(int(company)),
            "CustomerType": customer_type,
            "RequiredCarParkingSpaces": int(parking),
            "TotalOfSpecialRequests": int(special_requests)
        }

        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                suffix=".json",
                encoding="utf-8",
                delete=False
            ) as temp_file:
                json.dump(payload, temp_file, ensure_ascii=False)
                temp_path = temp_file.name

            try:
                with st.spinner("Running prediction..."):
                    result = predict_from_json(temp_path)
            finally:
                os.unlink(temp_path)

            st.divider()
            st.markdown("#### Prediction Results")

            col1, col2 = st.columns(2)

            with col1:
                st.metric(
                    "Predicted Average Daily Rate (ADR)",
                    f"{result['predicted_ADR']:.2f}"
                )

            with col2:
                probability = result["cancellation_probability"] * 100
                st.metric(
                    "Cancellation Probability",
                    f"{probability:.2f}%"
                )

            st.markdown("#### Cancellation Decision")

            if result["predicted_IsCanceled_at_0_50_threshold"] == 1:
                st.error(
                    "The model predicts that this booking may be cancelled."
                )
            else:
                st.success(
                    "The model predicts that this booking will not be cancelled."
                )

            st.caption(
                "Classification threshold: 0.50. "
                "Predictions use the selected Milestone 2 models."
            )

        except Exception as exc:
            st.error(f"Prediction failed: {exc}")


st.title("🏨 Hotel Booking Machine Learning System")
st.caption("City Hotel | CSE382 - Machine Learning | Milestone 2")
st.divider()

try:
    train_data = get_training_data()
except Exception as exc:
    st.error(f"Could not load M2 training data: {exc}")
    st.stop()

tabs = st.tabs([
    "Overview & EDA",
    "Model Comparison",
    "PCA & LDA",
    "Clustering",
    "Clustering Tuning",
    "Live Prediction"
])

with tabs[0]:
    show_overview(train_data)
    st.divider()
    show_eda(train_data)

with tabs[1]:
    show_model_comparison()

with tabs[2]:
    show_pca_lda()

with tabs[3]:
    show_clustering()

with tabs[4]:
    show_clustering_tuning()

with tabs[5]:
    show_prediction(train_data)

