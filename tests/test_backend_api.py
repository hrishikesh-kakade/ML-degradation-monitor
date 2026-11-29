"""API + SQLite auth tests. Need: fastapi, sqlalchemy, argon2-cffi, httpx and a trained model (run the pipeline first)."""
import os
import tempfile
from pathlib import Path

import pytest

for mod in ("fastapi", "sqlalchemy", "argon2", "httpx"):
    pytest.importorskip(mod)

os.environ["DATABASE_URL"] = f"sqlite:///{Path(tempfile.mkdtemp()).as_posix()}/test.db"
os.environ["ENVIRONMENT"] = "test"

from fastapi.testclient import TestClient  # noqa: E402

from backend.app.main import app  # noqa: E402
from mlmon.config import ART  # noqa: E402

pytestmark = pytest.mark.skipif(not (ART / "latest.json").exists(), reason="run the pipeline first")
USER = {"full_name": "Test User", "email": "test@example.com", "username": "tester", "password": "correct-horse-battery"}
SAMPLE = {"Age": 34, "Annual_Income": 52000, "Outstanding_Debt": 900, "Occupation": "Engineer", "Credit_Mix": "Good"}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:  # runs lifespan: loads model, creates SQLite tables
        yield c


def test_health_is_public(client):
    r = client.get("/api/v1/health")
    assert r.status_code == 200 and r.json()["database"] == "ready" and r.json()["model_artifacts"] == "ready"


def test_protected_routes_require_login(client):
    for path in ("/api/v1/alerts", "/api/v1/models", "/api/v1/monitoring/performance", "/api/v1/predictions/history"):
        assert client.get(path).status_code == 401


def test_register_login_predict_history(client):
    assert client.post("/api/v1/auth/register", json=USER).status_code == 201
    assert client.post("/api/v1/auth/register", json=USER).status_code == 409
    assert client.post("/api/v1/auth/login", json={"identifier": "tester", "password": "wrong-password!"}).status_code == 401
    assert client.post("/api/v1/auth/login", json={"identifier": "tester", "password": USER["password"]}).status_code == 200
    assert client.get("/api/v1/auth/me").json()["username"] == "tester"

    r = client.post("/api/v1/predictions", json=SAMPLE)
    assert r.status_code == 200 and abs(sum(r.json()["probabilities"].values()) - 1) < 1e-6
    assert client.post("/api/v1/predictions", json={"Age": 5}).status_code == 422
    hist = client.get("/api/v1/predictions/history").json()
    assert hist["row_count"] == 1 and hist["data"][0]["predicted_label"] == r.json()["predicted_label"]


def test_reports_are_strict_json(client):
    client.post("/api/v1/auth/login", json={"identifier": "tester", "password": USER["password"]})
    for path in ("monitoring/summary", "monitoring/performance", "monitoring/drift", "drift", "drift/numerical",
                 "drift/categorical", "alerts", "models", "models/metrics", "models/comparison", "monitoring/retrain-simulation"):
        r = client.get(f"/api/v1/{path}")
        assert r.status_code == 200, path
    assert client.get("/api/v1/alerts").json()["summary_counts"]


def test_logout_revokes_session(client):
    client.post("/api/v1/auth/login", json={"identifier": "tester", "password": USER["password"]})
    assert client.post("/api/v1/auth/logout").status_code == 204
    assert client.get("/api/v1/auth/me").status_code == 401
