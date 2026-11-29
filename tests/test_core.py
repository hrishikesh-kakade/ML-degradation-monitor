import numpy as np
import pandas as pd
import pytest

from mlmon import modeling, pipeline
from mlmon.data import clean, prepare_inference
from mlmon.drift import bh_adjust, drift_report, psi_numeric
from mlmon.config import FEATURES
from mlmon.synthetic import generate


@pytest.fixture(scope="module")
def raw():
    return generate(300, seed=1)


def test_schema_matches_kaggle(raw):
    assert raw.shape[1] == 28 and raw.Month.nunique() == 8


def test_cleaning_removes_junk(raw):
    df, flags = clean(raw)
    assert df[FEATURES].select_dtypes("number").shape[1] == 21
    assert df.Age.between(14, 100).all() and df.Num_of_Loan.dropna().between(0, 12).all()
    assert not df.Occupation.isin(["_______"]).any() and (df.Credit_Mix == "_").sum() == 0
    assert set(df.Credit_Score.unique()) <= {0, 1, 2} and flags.shape[0] == len(df)


def test_bh_matches_reference():
    assert np.allclose(bh_adjust([0.01, 0.04, 0.03, 0.005]), [0.02, 0.04, 0.04, 0.02])


def test_drift_effect_gate():
    rng = np.random.default_rng(0)
    ref = pd.DataFrame({"x": rng.normal(0, 1, 20000), "y": rng.normal(0, 1, 20000), "c": rng.choice(list("ab"), 20000)})
    cur = pd.DataFrame({"x": rng.normal(0.02, 1, 20000), "y": rng.normal(1, 1, 20000), "c": rng.choice(list("ab"), 20000)})
    r = drift_report(ref, cur, ["x", "y"], ["c"]).set_index("feature")
    assert r.loc["y", "drifted"] and not r.loc["x", "drifted"] and not r.loc["c", "drifted"]
    assert psi_numeric(ref.x, ref.x) < 1e-6


def test_prepare_inference_handles_missing():
    X = prepare_inference([{"Age": 30, "Occupation": None}])
    assert list(X.columns) == FEATURES and X.shape == (1, 25)


def test_pipeline_end_to_end(tmp_path, monkeypatch):
    for mod in (pipeline, modeling):
        monkeypatch.setattr(mod, "ART", tmp_path / "artifacts")
    monkeypatch.setattr(pipeline, "REPORTS", tmp_path / "reports")
    s = pipeline.run(synthetic=True, customers=400, fast=True)
    assert s["model_version"] == "v001" and 0.4 < s["baseline"]["macro_f1"] <= 1
    assert (tmp_path / "reports" / "alerts.csv").exists() and (tmp_path / "artifacts" / "latest.json").exists()
    assert len(s["alerts"]) == 4 and {a["status"] for a in s["alerts"]} <= {"Stable", "Watch", "Warning", "Critical"}
    model, meta = modeling.load_latest()
    assert model.predict_proba(prepare_inference([{"Age": 40}])).shape == (1, 3)
