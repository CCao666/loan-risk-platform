"""Manually reload the raw Lending Club loans."""

from datetime import datetime, timezone

from airflow import DAG
from airflow.operators.bash import BashOperator

PROJECT = "/opt/airflow/project"
BIN = "/opt/airflow/data-venv/bin"

with DAG(
    dag_id="refresh_loan_warehouse",
    start_date=datetime(2026, 1, 1, tzinfo=timezone.utc),
    schedule=None,
    catchup=False,
    max_active_runs=1,
) as dag:
    load_raw = BashOperator(
        task_id="load_raw",
        bash_command=f"{BIN}/python -u ingestion/load.py",
        cwd=PROJECT,
        do_xcom_push=False,
    )
