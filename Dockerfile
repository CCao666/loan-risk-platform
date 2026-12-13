FROM python:3.11-slim

WORKDIR /app

COPY ingestion/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt dbt-core==1.8.9 dbt-postgres==1.8.2

COPY ingestion ./ingestion
COPY warehouse ./warehouse

CMD ["sh", "-c", "python -u ingestion/load.py && dbt run --project-dir warehouse --profiles-dir warehouse"]
