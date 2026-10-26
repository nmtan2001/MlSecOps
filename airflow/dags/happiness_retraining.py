"""Schedule guarded model retraining via the REST API."""

from datetime import datetime, timezone

from airflow import DAG
from airflow.operators.python import PythonOperator
from happiness_ml.airflow_jobs import trigger_training


with DAG(
    dag_id="world_happiness_guarded_retraining",
    description="Weekly training with MLflow champion promotion checks",
    start_date=datetime(2025, 1, 1, tzinfo=timezone.utc),
    schedule="0 3 * * 1",
    catchup=False,
    max_active_runs=1,
    default_args={"retries": 0},
    tags=["mlops"],
) as dag:
    PythonOperator(task_id="train_via_api", python_callable=trigger_training)
