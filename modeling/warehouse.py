"""Read feature rows in the order of a saved loan split."""

import csv
from contextlib import closing
from io import StringIO

import numpy as np
import pandas as pd
import psycopg2
from scipy.sparse import vstack

from modeling.features import INPUT_COLUMNS, make_features

MART = "analytics.fct_loan_features"


def iter_recorded_loans(split, batch_size=20_000):
    columns = ("loan_id", "is_default", "issue_date", *INPUT_COLUMNS)
    projection = ", ".join(f"loans.{column}" for column in columns)
    with closing(psycopg2.connect("")) as conn, conn, conn.cursor() as cursor:
        cursor.execute("CREATE TEMP TABLE requested (position integer, loan_id text)")
        with StringIO() as request:
            csv.writer(request).writerows(enumerate(split["loan_id"]))
            request.seek(0)
            cursor.copy_expert("COPY requested FROM STDIN WITH (FORMAT csv)", request)

        with conn.cursor("recorded_split") as stream:
            stream.execute(f"""
                SELECT {projection}
                FROM requested
                JOIN {MART} AS loans USING (loan_id)
                ORDER BY requested.position
            """)
            position = 0
            while rows := stream.fetchmany(batch_size):
                chunk = pd.DataFrame.from_records(rows, columns=columns)
                expected = split["loan_id"].iloc[position:position + len(chunk)].reset_index(drop=True)
                if not chunk["loan_id"].equals(expected):
                    raise ValueError("The warehouse rows do not match the saved loan split")
                position += len(chunk)
                yield chunk
    if position != len(split):
        raise ValueError("Some loan IDs from the saved split are missing")


def read_recorded_loans(split):
    return pd.concat(iter_recorded_loans(split), ignore_index=True)



def encode_recorded_loans(ids, preprocessor):
    sparse = preprocessor.sparse_output_
    shape = (len(ids), len(preprocessor.get_feature_names_out()))
    features = [] if sparse else np.empty(shape)
    labels = np.empty(len(ids), dtype=np.int8)
    start = 0
    for chunk in iter_recorded_loans(ids):
        block = preprocessor.transform(make_features(chunk))
        stop = start + len(chunk)
        if sparse:
            features.append(block)
        else:
            features[start:stop] = block
        labels[start:stop] = chunk.is_default
        start = stop
    return (vstack(features) if sparse else features), labels
