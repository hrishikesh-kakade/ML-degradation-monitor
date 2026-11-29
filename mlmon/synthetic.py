"""Synthetic stand-in with the exact schema/dirt of the Kaggle file (for tests/offline demos only).
Later months contain built-in covariate + concept drift."""
import numpy as np
import pandas as pd

from .config import MONTHS

OCC = ["Scientist", "Teacher", "Engineer", "Entrepreneur", "Developer", "Lawyer", "Media_Manager", "Doctor",
       "Journalist", "Manager", "Accountant", "Musician", "Mechanic", "Writer", "Architect"]
LOANS = ["Auto Loan", "Credit-Builder Loan", "Personal Loan", "Home Equity Loan", "Mortgage Loan",
         "Student Loan", "Debt Consolidation Loan", "Payday Loan"]
PB = ["Low_spent_Small_value_payments", "Low_spent_Medium_value_payments", "Low_spent_Large_value_payments",
      "High_spent_Small_value_payments", "High_spent_Medium_value_payments", "High_spent_Large_value_payments"]
COLS = ["ID", "Customer_ID", "Month", "Name", "Age", "SSN", "Occupation", "Annual_Income", "Monthly_Inhand_Salary",
        "Num_Bank_Accounts", "Num_Credit_Card", "Interest_Rate", "Num_of_Loan", "Type_of_Loan", "Delay_from_due_date",
        "Num_of_Delayed_Payment", "Changed_Credit_Limit", "Num_Credit_Inquiries", "Credit_Mix", "Outstanding_Debt",
        "Credit_Utilization_Ratio", "Credit_History_Age", "Payment_of_Min_Amount", "Total_EMI_per_month",
        "Amount_invested_monthly", "Payment_Behaviour", "Monthly_Balance", "Credit_Score"]


def generate(n_customers=3000, seed=42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n, T = n_customers, len(MONTHS)
    risk = rng.normal(size=n)
    income = np.clip(np.exp(rng.normal(10.7, 0.5, n) - 0.15 * risk), 8000, 180000)
    st = {
        "Age": np.clip(rng.normal(34, 10, n), 18, 70).round(),
        "Occupation": rng.choice(OCC, n),
        "Annual_Income": income.round(2),
        "Num_Bank_Accounts": np.clip(rng.poisson(5 + risk), 0, 11),
        "Num_Credit_Card": np.clip(rng.poisson(5 + 0.5 * risk), 1, 11),
        "Interest_Rate": np.clip(14 + 4 * risk + rng.normal(0, 3, n), 1, 34).round(),
        "Num_of_Loan": np.clip(rng.poisson(np.clip(3 + 0.6 * risk, 0.1, None)), 0, 9),
    }
    hist0 = np.clip(rng.normal(220 - 30 * risk, 70), 12, 380)
    rows = []
    for m in range(T):
        d = max(0, m - 4) / 3.0  # drift ramps in for months 6-8
        delay = np.clip(rng.poisson(np.clip(15 + 6 * risk + 7 * d, 1, None)), 0, 67)
        debt = np.clip(np.exp(rng.normal(6.6 + 0.5 * risk + 0.35 * d, 0.6)), 10, 4999)
        sal = income / 12 * 0.85
        emi = np.clip(np.exp(rng.normal(3.8 + 0.3 * risk, 0.7)), 0, 1800)
        inv = np.clip(np.exp(rng.normal(4.3, 0.8, n)), 0, 1900)
        bal = np.clip(sal * 0.25 - emi - inv * 0.3 + rng.normal(0, 60, n), -300, 1600)
        p = [.25, .18, .08, .17, .17, .15] if d == 0 else [.17, .15, .08, .25, .2, .15]
        s = risk * (1 - 0.35 * d) + 0.4 * d * (debt - debt.mean()) / debt.std() + rng.normal(0, 0.5 + 0.3 * d, n)
        mix_s = risk + rng.normal(0, 0.5, n)
        rows.append(pd.DataFrame({
            "Customer_ID": [f"CUS_0x{i:05x}" for i in range(n)], "Month": MONTHS[m], "_m": m,
            **st,
            "Monthly_Inhand_Salary": sal.round(2),
            "Delay_from_due_date": delay,
            "Num_of_Delayed_Payment": np.clip(rng.poisson(np.clip(12 + 4 * risk + 3 * d, 1, None)), 0, 28),
            "Changed_Credit_Limit": rng.normal(10, 6, n).round(2),
            "Num_Credit_Inquiries": np.clip(rng.poisson(np.clip(5 + 2 * risk + 2 * d, 0.5, None)), 0, 17),
            "Credit_Mix": np.where(mix_s > 0.6, "Bad", np.where(mix_s < -0.6, "Good", "Standard")),
            "Outstanding_Debt": debt.round(2),
            "Credit_Utilization_Ratio": np.clip(rng.normal(32 + 3 * risk + 3 * d, 5), 20, 50),
            "Credit_History_Age": [f"{int(h + m) // 12} Years and {int(h + m) % 12} Months" for h in hist0],
            "Payment_of_Min_Amount": rng.choice(["Yes", "No", "NM"], n, p=[.52, .35, .13]),
            "Total_EMI_per_month": emi.round(2), "Amount_invested_monthly": inv.round(2),
            "Payment_Behaviour": rng.choice(PB, n, p=p), "Monthly_Balance": bal.round(2), "_s": s,
        }))
    df = pd.concat(rows).sort_values(["Customer_ID", "_m"], kind="stable").reset_index(drop=True)
    q1, q2 = np.quantile(df["_s"], [0.18, 0.71])  # ~18% Good / 53% Standard / 29% Poor
    df["Credit_Score"] = np.where(df["_s"] < q1, "Good", np.where(df["_s"] < q2, "Standard", "Poor"))
    df = df.drop(columns=["_s", "_m"])
    df["Type_of_Loan"] = [", ".join(rng.choice(LOANS, int(k))) if k else "No Loan" for k in df["Num_of_Loan"]]
    df["ID"] = [f"0x{i + 5634:x}" for i in range(len(df))]
    df["Name"] = [f"Name{i // T}" for i in range(len(df))]
    df["SSN"] = [f"{rng.integers(100, 999)}-{rng.integers(10, 99)}-{rng.integers(1000, 9999)}" for _ in range(len(df))]
    return _dirty(df, rng)


def _dirty(df: pd.DataFrame, rng) -> pd.DataFrame:
    N = len(df)
    out = df.copy()
    for col in ["Age", "Annual_Income", "Num_of_Loan", "Num_of_Delayed_Payment", "Changed_Credit_Limit",
                "Outstanding_Debt", "Amount_invested_monthly", "Monthly_Balance", "Num_Bank_Accounts"]:
        s = out[col].astype(str)
        junk = rng.random(N) < 0.005
        s = s.where(~junk, pd.Series(rng.choice(["-500", "8000", "1496", "-100", "99999999"], N), index=s.index))
        under = rng.random(N) < 0.05
        out[col] = s.where(~under, s + "_")
    for col, tok, p in [("Occupation", "_______", .07), ("Credit_Mix", "_", .20), ("Payment_Behaviour", "!@9#%8", .07)]:
        out[col] = out[col].where(rng.random(N) >= p, tok)
    out["Changed_Credit_Limit"] = out["Changed_Credit_Limit"].astype(str).where(rng.random(N) >= .02, "_")
    out["Monthly_Balance"] = out["Monthly_Balance"].astype(str).where(rng.random(N) >= .01, "#F%$D@*&8")
    for col, p in [("Name", .09), ("Monthly_Inhand_Salary", .15), ("Type_of_Loan", .11), ("Num_of_Delayed_Payment", .07),
                   ("Credit_History_Age", .09), ("Amount_invested_monthly", .045)]:
        out[col] = out[col].astype(str).where(rng.random(N) >= p, "")
    return out[COLS].astype(str)
