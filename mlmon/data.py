"""Loading and cleaning of the Kaggle 'Credit score classification' train.csv (100k x 28, dirty)."""
import re

import numpy as np
import pandas as pd

from .config import CAT_FEATURES, CLASSES, DATA_RAW, MONTHS, NUM_FEATURES, TARGET

RAW_NUM = {  # raw numeric column -> (min, max) validity bounds; values outside become NaN
    "Age": (14, 100), "Annual_Income": (0, 1e6), "Monthly_Inhand_Salary": (0, 2e4),
    "Num_Bank_Accounts": (0, 20), "Num_Credit_Card": (0, 20), "Interest_Rate": (0, 60),
    "Num_of_Loan": (0, 12), "Delay_from_due_date": (-10, 100), "Num_of_Delayed_Payment": (0, 40),
    "Changed_Credit_Limit": (-50, 50), "Num_Credit_Inquiries": (0, 50), "Outstanding_Debt": (0, 1e5),
    "Credit_Utilization_Ratio": (0, 100), "Total_EMI_per_month": (0, 5000),
    "Amount_invested_monthly": (0, 5000), "Monthly_Balance": (-1e4, 1e5),
}
STATIC_NUM = ["Age", "Annual_Income", "Monthly_Inhand_Salary", "Num_Bank_Accounts",
              "Num_Credit_Card", "Interest_Rate", "Num_of_Loan"]
JUNK_CAT = {"_", "_______", "!@9#%8", "#F%$D@*&8", "nan", "NaN", "", "None"}
_HIST = re.compile(r"(\d+)\s*Years?\s*and\s*(\d+)\s*Months?", re.I)


def load_raw(path=DATA_RAW) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[])


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.astype(str).str.strip().str.replace(r"[_,]", "", regex=True), errors="coerce")


def _month_idx(s: pd.Series) -> pd.Series:
    lookup = {m.lower(): i + 1 for i, m in enumerate(MONTHS)}
    def f(v):
        v = str(v).strip().lower()
        return lookup.get(v, int(v) if v.isdigit() else np.nan)
    return s.map(f)


def add_engineered(df: pd.DataFrame) -> pd.DataFrame:
    sal = df["Monthly_Inhand_Salary"].where(df["Monthly_Inhand_Salary"] > 0)
    inc = df["Annual_Income"].where(df["Annual_Income"] > 0)
    df["Debt_to_Income"] = df["Outstanding_Debt"] / inc
    df["EMI_to_Salary"] = df["Total_EMI_per_month"] / sal
    df["Balance_to_Salary"] = df["Monthly_Balance"] / sal
    if "Type_of_Loan" in df:
        t = df["Type_of_Loan"].fillna("").astype(str).str.replace(r"\band\b", ",", regex=True)
        parts = t.str.split(",").map(lambda xs: sum(1 for x in xs if x.strip() and x.strip() not in ("No Loan", "Not Specified", "nan")))
        df["Num_Loan_Types"] = parts.astype(float)
    else:
        df["Num_Loan_Types"] = df.get("Num_of_Loan", np.nan)
    return df.replace([np.inf, -np.inf], np.nan)


def clean(raw: pd.DataFrame):
    """Return (clean_df, invalid_flags). Tolerates missing columns (used for API batches too).

    invalid_flags: boolean frame, True where a raw value was junk/out-of-range (before imputation).
    """
    df = raw.copy()
    flags = pd.DataFrame(index=df.index)
    for col, (lo, hi) in RAW_NUM.items():
        if col not in df:
            continue
        v = _num(df[col])
        bad = v.isna() | (v < lo) | (v > hi)
        flags[col] = bad
        df[col] = v.where(~bad)
    for col in CAT_FEATURES:
        if col in df:
            v = df[col].astype(str).str.strip()
            junk = v.isin(JUNK_CAT)
            flags[col] = junk
            df[col] = v.where(~junk, "Unknown")
    if "Credit_History_Age" in df:
        m = df["Credit_History_Age"].astype(str).str.extract(_HIST).astype(float)
        df["Credit_History_Age_Months"] = m[0] * 12 + m[1]
        flags["Credit_History_Age_Months"] = df["Credit_History_Age_Months"].isna()
    elif "Credit_History_Age_Months" in df:
        df["Credit_History_Age_Months"] = pd.to_numeric(df["Credit_History_Age_Months"], errors="coerce")
    if "Month" in df:
        df["Month_idx"] = _month_idx(df["Month"])
        df["Month"] = df["Month_idx"].map(lambda i: MONTHS[int(i) - 1] if pd.notna(i) else np.nan)
    # static attributes: repair using the same customer's other rows
    if "Customer_ID" in df:
        g = df.groupby("Customer_ID")
        for col in STATIC_NUM:
            if col in df:
                df[col] = df[col].fillna(g[col].transform("median"))
        if "Occupation" in df:
            occ = df["Occupation"].replace("Unknown", np.nan)
            df["Occupation"] = occ.groupby(df["Customer_ID"]).transform("first").fillna("Unknown")
    for c in list(RAW_NUM) + ["Type_of_Loan"]:
        if c not in df:
            df[c] = np.nan
    df = add_engineered(df)
    if TARGET in df:
        df[TARGET] = df[TARGET].map({c: i for i, c in enumerate(CLASSES)})
        df = df[df[TARGET].notna()].copy()
        df[TARGET] = df[TARGET].astype(int)
        flags = flags.loc[df.index]
    for c in NUM_FEATURES:
        if c not in df:
            df[c] = np.nan
    for c in CAT_FEATURES:
        if c not in df:
            df[c] = "Unknown"
    return df, flags


def split_by_month(df: pd.DataFrame, train_months=3, val_months=1):
    months = sorted(df["Month_idx"].dropna().unique())
    tr, va = months[:train_months], months[train_months:train_months + val_months]
    mon = months[train_months + val_months:]
    return (df[df.Month_idx.isin(tr)], df[df.Month_idx.isin(va)], df[df.Month_idx.isin(mon)])


def prepare_inference(records: list) -> pd.DataFrame:
    df, _ = clean(pd.DataFrame(records))
    return df[NUM_FEATURES + CAT_FEATURES]
