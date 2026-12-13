"""Refresh the warehouse's raw loan table from the local Lending Club CSV."""

import os
from contextlib import closing
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path

import pandas as pd
import psycopg2
from psycopg2 import sql

RAW_COLUMNS = (
    "id", "loan_amnt", "term", "int_rate", "installment", "grade", "sub_grade",
    "emp_length", "home_ownership", "annual_inc", "verification_status", "issue_d",
    "loan_status", "purpose", "addr_state", "dti", "delinq_2yrs",
    "earliest_cr_line", "fico_range_low", "fico_range_high", "inq_last_6mths",
    "open_acc", "pub_rec", "revol_bal", "revol_util", "total_acc",
    "application_type", "mort_acc", "pub_rec_bankruptcies",
)
TABLE_COLUMNS = (*RAW_COLUMNS, "_ingested_at", "_source_file")


def load_loans(source: Path) -> int:
    ingested_at = datetime.now(timezone.utc).isoformat()
    column_definitions = sql.SQL(", ").join(
        sql.SQL("{} text").format(sql.Identifier(column)) for column in TABLE_COLUMNS
    )
    column_names = sql.SQL(", ").join(map(sql.Identifier, TABLE_COLUMNS))
    copy_query = sql.SQL(
        "COPY raw.lending_club_loans ({}) FROM STDIN WITH (FORMAT csv)"
    ).format(column_names)

    total = 0
    with closing(psycopg2.connect("")) as conn, conn, conn.cursor() as cursor:
        cursor.execute("CREATE SCHEMA IF NOT EXISTS raw")
        cursor.execute(
            sql.SQL("CREATE TABLE IF NOT EXISTS raw.lending_club_loans ({})")
            .format(column_definitions)
        )
        # Keep the table object in place so the staging view survives a refresh.
        cursor.execute("TRUNCATE raw.lending_club_loans")
        with pd.read_csv(source, usecols=RAW_COLUMNS, dtype=str, chunksize=100_000) as reader:
            for chunk in reader:
                loans = chunk.loc[chunk["loan_amnt"].notna(), list(RAW_COLUMNS)].copy()
                loans["_ingested_at"] = ingested_at
                loans["_source_file"] = source.name

                with StringIO() as buffer:
                    loans.to_csv(buffer, index=False, header=False)
                    buffer.seek(0)
                    cursor.copy_expert(copy_query, buffer)
                total += len(loans)
    return total


if __name__ == "__main__":
    count = load_loans(Path(os.environ["LOANS_CSV"]))
    print(f"Loaded {count:,} rows into raw.lending_club_loans")
