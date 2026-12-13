"""Serve the fitted loan-default scoring pipeline."""

import json
from functools import lru_cache
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

MODEL_PATH = Path("reports/model.joblib")
RiskBand = Literal["low", "medium", "high"]


class LoanApplication(BaseModel):
    loan_amnt: float = Field(gt=0)
    term_months: Literal[36, 60]
    int_rate: float = Field(ge=0)
    installment: float = Field(gt=0)
    grade: Literal["A", "B", "C", "D", "E", "F", "G"]
    emp_length_years: int | None = Field(default=None, ge=0, le=10)
    home_ownership: str = "RENT"
    annual_inc: float = Field(ge=0)
    verification_status: str = "Verified"
    purpose: str = "debt_consolidation"
    addr_state: str = Field(min_length=2, max_length=2)
    application_type: str = "Individual"
    dti: float | None = None
    delinq_2yrs: float = 0
    fico_range_low: float = Field(ge=300, le=850)
    fico_range_high: float = Field(ge=300, le=850)
    inq_last_6mths: float = 0
    open_acc: float = 0
    pub_rec: float = 0
    revol_bal: float = 0
    revol_util: float | None = None
    total_acc: float = 0
    mort_acc: float | None = None
    pub_rec_bankruptcies: float | None = None
    credit_history_years: float = Field(ge=0)

    model_config = ConfigDict(
        allow_inf_nan=False,
        json_schema_extra={"examples": [{
            "loan_amnt": 15000, "term_months": 36, "int_rate": 12.5,
            "installment": 502.0, "grade": "B", "emp_length_years": 5,
            "home_ownership": "RENT", "annual_inc": 65000, "verification_status": "Verified",
            "purpose": "debt_consolidation", "addr_state": "MA", "application_type": "Individual",
            "dti": 18.2, "delinq_2yrs": 0, "fico_range_low": 700, "fico_range_high": 704,
            "inq_last_6mths": 1, "open_acc": 10, "pub_rec": 0, "revol_bal": 12000,
            "revol_util": 45.0, "total_acc": 22, "mort_acc": 0, "pub_rec_bankruptcies": 0,
            "credit_history_years": 9.5,
        }]},
    )


class RiskScore(BaseModel):
    default_probability: float
    risk_band: RiskBand
    model: str


@lru_cache
def load_model():
    pipeline = joblib.load(MODEL_PATH)
    metadata = json.loads(MODEL_PATH.with_name("experiment.json").read_text())
    return pipeline, metadata["best_model"]


def band_for(probability: float) -> RiskBand:
    if probability < 0.15:
        return "low"
    if probability < 0.35:
        return "medium"
    return "high"


app = FastAPI(title="Loan Risk Platform API", version="1.0.0")


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_available": MODEL_PATH.is_file() and MODEL_PATH.with_name("experiment.json").is_file(),
    }


@app.post("/predict", response_model=RiskScore)
def predict(loan: LoanApplication):
    try:
        pipeline, model_name = load_model()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail="Trained model is unavailable") from exc

    probability = float(pipeline.predict_proba(pd.DataFrame([loan.model_dump()]))[0, 1])
    return RiskScore(
        default_probability=round(probability, 4),
        risk_band=band_for(probability),
        model=model_name,
    )
