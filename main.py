from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd
import numpy as np

app = FastAPI()

# Load once at startup
rf_model = joblib.load("final_model.joblib")
util_cap = joblib.load("util_cap.joblib")
income_cap = joblib.load("income_cap.joblib")
debt_cap = joblib.load("debt_cap.joblib")

class LoanApplication(BaseModel):
    RevolvingUtilizationOfUnsecuredLines: float
    age: int
    NumberOfTime30to59DaysPastDueNotWorse: int
    DebtRatio: float
    MonthlyIncome: float
    NumberOfOpenCreditLinesAndLoans: int
    NumberOfTimes90DaysLate: int
    NumberRealEstateLoansOrLines: int
    NumberOfTime60to89DaysPastDueNotWorse: int
    NumberOfDependents: float

@app.post("/predict")
def predict(data: LoanApplication):

    row = {
        "RevolvingUtilizationOfUnsecuredLines": data.RevolvingUtilizationOfUnsecuredLines,
        "age": data.age,
        "NumberOfTime30-59DaysPastDueNotWorse": data.NumberOfTime30to59DaysPastDueNotWorse,
        "DebtRatio": data.DebtRatio,
        "MonthlyIncome": data.MonthlyIncome,
        "NumberOfOpenCreditLinesAndLoans": data.NumberOfOpenCreditLinesAndLoans,
        "NumberOfTimes90DaysLate": data.NumberOfTimes90DaysLate,
        "NumberRealEstateLoansOrLines": data.NumberRealEstateLoansOrLines,
        "NumberOfTime60-89DaysPastDueNotWorse": data.NumberOfTime60to89DaysPastDueNotWorse,
        "NumberOfDependents": data.NumberOfDependents,
    }
    df = pd.DataFrame([row])

    # --- Fixed rules, same order as training ---
    for col in ["NumberOfTime30-59DaysPastDueNotWorse",
                "NumberOfTime60-89DaysPastDueNotWorse",
                "NumberOfTimes90DaysLate"]:
        df[col] = df[col].replace([96, 98], np.nan)
    
    df["RevolvingUtilizationOfUnsecuredLines"] = df["RevolvingUtilizationOfUnsecuredLines"].clip(upper=util_cap)
    df["MonthlyIncome"] = df["MonthlyIncome"].clip(upper=income_cap)
    df["DebtRatio"] = df["DebtRatio"].clip(upper=debt_cap)

    df = df[rf_model.feature_names_in_]

    proba = rf_model.predict_proba(df)[0][1]
    prediction = int(rf_model.predict(df)[0])

    return {
        "default_prediction": prediction,
        "risk_probability": round(float(proba), 4)
    }
