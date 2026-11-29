"""Central configuration. Thresholds can be overridden with a config.json in the project root."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw" / "train.csv"
ART = ROOT / "artifacts"
REPORTS = ROOT / "reports"

MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August"]
TARGET = "Credit_Score"
CLASSES = ["Poor", "Standard", "Good"]  # encoded 0, 1, 2

NUM_FEATURES = [
    "Age", "Annual_Income", "Monthly_Inhand_Salary", "Num_Bank_Accounts", "Num_Credit_Card",
    "Interest_Rate", "Num_of_Loan", "Delay_from_due_date", "Num_of_Delayed_Payment",
    "Changed_Credit_Limit", "Num_Credit_Inquiries", "Outstanding_Debt", "Credit_Utilization_Ratio",
    "Credit_History_Age_Months", "Total_EMI_per_month", "Amount_invested_monthly", "Monthly_Balance",
    # engineered
    "Debt_to_Income", "EMI_to_Salary", "Balance_to_Salary", "Num_Loan_Types",
]
CAT_FEATURES = ["Occupation", "Credit_Mix", "Payment_of_Min_Amount", "Payment_Behaviour"]
FEATURES = NUM_FEATURES + CAT_FEATURES
DROP_COLS = ["ID", "Customer_ID", "Name", "SSN"]  # identifiers / PII, never used as features

THRESHOLDS = {
    "f1_drop": 0.03,          # macro-F1 drop vs baseline that triggers Warning
    "auc_drop": 0.02,         # ROC-AUC (OvR macro) drop that triggers Warning
    "critical_mult": 2.0,     # Critical = drop >= critical_mult * threshold
    "alpha": 0.05,            # FDR level for drift tests
    "psi_moderate": 0.10,     # effect-size gate: a feature only counts as drifted if PSI >= this
    "psi_high": 0.25,
    "drift_share_watch": 0.25,  # share of drifted features that triggers a Watch status
    "bootstrap": 200,
}
_cfg = ROOT / "config.json"
if _cfg.exists():
    THRESHOLDS.update(json.loads(_cfg.read_text()))
