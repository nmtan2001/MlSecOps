"""Streamlit presentation for the Evidently prediction-drift report."""

from __future__ import annotations

import os
from pathlib import Path

import streamlit as st

from happiness_ml.event_store import load_events
from happiness_ml.monitoring import (
    MINIMUM_CURRENT_ROWS,
    create_drift_report_html,
    load_champion_model,
    prepare_drift_datasets,
)
from happiness_ml.training import REGISTERED_MODEL


def main() -> None:
    st.set_page_config(page_title="World Happiness Drift Monitor", layout="wide")
    st.title("World Happiness Model Drift")
    st.caption("Compares validation-period features and Champion predictions with live API traffic.")

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
    data_path = Path(os.getenv("HAPPINESS_DATA_PATH", "data/raw/world_happiness_report_2005_2021.csv"))
    event_database = Path(os.getenv("API_EVENT_DATABASE", "data/api_events.sqlite"))
    try:
        model_version, model = load_champion_model(tracking_uri, REGISTERED_MODEL)
        datasets = prepare_drift_datasets(data_path, load_events(event_database), model_version, model)
    except Exception as error:
        st.error(f"Could not load drift data: {error}")
        return

    metric_column, count_column = st.columns(2)
    metric_column.metric("Champion version", model_version)
    count_column.metric("Matching predictions", len(datasets.current))
    if len(datasets.current) < MINIMUM_CURRENT_ROWS:
        st.info(
            f"Send at least {MINIMUM_CURRENT_ROWS} successful predictions to this Champion version "
            "to generate the drift report."
        )
        return

    try:
        report_html = create_drift_report_html(datasets.reference, datasets.current)
    except Exception as error:
        st.error(f"Could not create Evidently report: {error}")
        return

    st.iframe(report_html, height=1000)
    st.subheader("Latest matching predictions")
    st.dataframe(datasets.current.tail(20), width="stretch")


if __name__ == "__main__":
    main()
