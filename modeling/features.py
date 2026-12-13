"""Application-time inputs and preprocessing shared by all candidates."""

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RAW_NUMERIC = (
    "loan_amnt", "term_months", "int_rate", "installment", "emp_length_years",
    "annual_inc", "dti", "delinq_2yrs", "fico_range_low", "fico_range_high",
    "inq_last_6mths", "open_acc", "pub_rec", "revol_bal", "revol_util",
    "total_acc", "mort_acc", "pub_rec_bankruptcies", "credit_history_years",
)
CATEGORICAL = (
    "grade", "home_ownership", "verification_status", "purpose", "addr_state",
    "application_type",
)
DERIVED = ("fico_avg", "loan_to_income", "installment_to_income")
BASE_FEATURES = tuple(name for name in RAW_NUMERIC if name not in {"fico_range_low", "fico_range_high"})
NUMERIC = BASE_FEATURES + DERIVED
INPUT_COLUMNS = RAW_NUMERIC + CATEGORICAL


def make_features(loans):
    income = loans["annual_inc"].where(loans["annual_inc"] > 0)
    columns = loans.loc[:, list(BASE_FEATURES + CATEGORICAL)].copy()
    columns["fico_avg"] = (loans["fico_range_low"] + loans["fico_range_high"]) / 2
    columns["loan_to_income"] = loans["loan_amnt"] / income
    columns["installment_to_income"] = 12 * loans["installment"] / income
    for name in CATEGORICAL:
        columns[name] = columns[name].where(columns[name].notna(), np.nan)
    return columns


def make_preprocessor():
    numeric = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    categorical = make_pipeline(
        SimpleImputer(strategy="most_frequent"),
        OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=0.005),
    )
    return ColumnTransformer(
        [("numeric", numeric, list(NUMERIC)), ("categorical", categorical, list(CATEGORICAL))],
        verbose_feature_names_out=False,
    )
