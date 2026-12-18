from fastapi.testclient import TestClient

from src.api.main import app

client = TestClient(app)
ADMIN = {"X-API-Key": "test-key"}
NORMAL = {
    "requests_per_min": 45.0, "avg_latency_ms": 110.0, "payload_size_bytes": 1900.0,
    "error_4xx_5xx_ratio": 0.01, "unique_endpoints_count": 3, "user_agent_entropy": 3.9,
}
ATTACK = {
    "requests_per_min": 450.0, "avg_latency_ms": 900.0, "payload_size_bytes": 100.0,
    "error_4xx_5xx_ratio": 0.7, "unique_endpoints_count": 30, "user_agent_entropy": 1.0,
}


def test_health_and_model_info():
    assert client.get("/health").json()["status"] == "healthy"
    info = client.get("/model-info").json()
    assert "active_model_version" in info and "metadata" in info


def test_predict_normal_and_attack():
    normal = client.post("/predict", json=NORMAL)
    assert normal.status_code == 200
    assert normal.json()["is_anomaly"] == 0
    attack = client.post("/predict", json=ATTACK).json()
    assert attack["is_anomaly"] == 1
    assert attack["rl_action"] in ("CAPTCHA Challenge", "Block IP", "Rate-Limit 50%")


def test_predict_rejects_invalid_payloads():
    assert client.post("/predict", json={**NORMAL, "error_4xx_5xx_ratio": 5}).status_code == 422
    assert client.post("/predict", json={**NORMAL, "requests_per_min": -1}).status_code == 422
    assert client.post("/predict", json={**NORMAL, "traffic_regime": "hacked"}).status_code == 422


def test_admin_endpoints_require_api_key():
    for method, path in [("post", "/reload-model"), ("post", "/drift-check"), ("post", "/simulate")]:
        assert getattr(client, method)(path).status_code == 401
        assert getattr(client, method)(path, headers={"X-API-Key": "wrong"}).status_code == 401


def test_simulate_and_recent_logs():
    res = client.post("/simulate", params={"regime": "normal", "n": 10}, headers=ADMIN)
    assert res.status_code == 200 and res.json()["processed"] == 10
    logs = client.get("/recent-logs", params={"limit": 5}).json()
    assert len(logs) == 5 and "rl_action" in logs[0]


def test_reload_model_with_key():
    res = client.post("/reload-model", headers=ADMIN)
    assert res.status_code == 200 and res.json()["status"] == "reloaded"


def test_drift_check_endpoint_returns_decision_without_dispatching():
    client.post("/simulate", params={"regime": "normal", "n": 40}, headers=ADMIN)
    res = client.post("/drift-check", params={"trigger": False}, headers=ADMIN)
    assert res.status_code == 200
    body = res.json()
    assert "drift_detected" in body and body["github_workflow_triggered"] is False
