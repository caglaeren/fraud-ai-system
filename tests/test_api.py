import pytest
import yaml


def test_health_ok(client):
    res = client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "healthy"
    assert body["model_loaded"] is True


def test_predict_normal_transaction(client, payload):
    res = client.post("/predict", json=payload)
    assert res.status_code == 200
    body = res.json()
    assert 0.0 <= body["risk_score"] <= 1.0
    assert body["risk_score"] == pytest.approx(0.2)
    assert body["risk_level"] == "none"
    assert body["status"] == "approved"
    assert body["is_fraud"] is False
    assert body["recommendations"] == ["Process normally"]


def test_predict_feature_order_and_scaling(client, api_module, payload):
    """Modele giden vektor: [Time_scaled, V1..V28, Amount_scaled], toplam 30 ozellik."""
    client.post("/predict", json=payload)
    x = api_module.model.last_input
    assert x.shape == (1, 30)
    assert x[0, 0] == pytest.approx((43200 - 94813.0) / 47488.0)
    assert x[0, 29] == pytest.approx((125.5 - 88.0) / 250.0)
    assert list(x[0, 1:29]) == pytest.approx(payload["v_features"])


@pytest.mark.parametrize(
    "score, level, status, is_fraud",
    [
        (0.35, "low", "approved", False),
        (0.60, "medium", "flagged", True),
        (0.75, "high", "manual_review", True),
        (0.95, "critical", "blocked", True),
    ],
)
def test_predict_risk_levels(client, api_module, payload, score, level, status, is_fraud):
    api_module.model.score = score
    body = client.post("/predict", json=payload).json()
    assert body["risk_level"] == level
    assert body["status"] == status
    assert body["is_fraud"] is is_fraud


def test_blocked_transaction_recommends_notifying_security(client, api_module, payload):
    api_module.model.score = 0.95
    body = client.post("/predict", json=payload).json()
    assert "Notify security team" in body["recommendations"]


def test_rules_boost_risk_for_test_fraud_amount(client, payload):
    payload["amount"] = 12345
    body = client.post("/predict", json=payload).json()
    assert "Test Fraud Amount" in body["rules_triggered"]
    assert "High Amount" in body["rules_triggered"]
    # model 0.2 + High (+0.15) + Critical (+0.3)
    assert body["risk_score"] == pytest.approx(0.65)
    assert body["is_fraud"] is True


def test_rejects_wrong_feature_count(client, payload):
    payload["v_features"] = [0.0] * 27
    assert client.post("/predict", json=payload).status_code == 422


@pytest.mark.parametrize("amount", [0, -5])
def test_rejects_non_positive_amount(client, payload, amount):
    payload["amount"] = amount
    assert client.post("/predict", json=payload).status_code == 422


def test_rejects_time_out_of_range(client, payload):
    payload["time"] = 90000
    assert client.post("/predict", json=payload).status_code == 422


def test_predict_writes_stream_and_counters_to_redis(client, api_module, payload):
    client.post("/predict", json=payload)
    ops = api_module.r.executed
    names = [name for name, _ in ops]
    assert "lpush" in names and "ltrim" in names and "incrbyfloat" in names
    assert ("incr", ("stats:total_processed",)) in ops
    # normal islemde fraud sayaci artmamali
    assert ("incr", ("stats:total_fraud",)) not in ops


def test_fraud_increments_fraud_counter(client, api_module, payload):
    api_module.model.score = 0.95
    client.post("/predict", json=payload)
    assert ("incr", ("stats:total_fraud",)) in api_module.r.executed


def test_predict_works_when_redis_is_down(client, api_module, payload, monkeypatch):
    class BrokenRedis:
        def pipeline(self):
            raise ConnectionError("redis down")

    monkeypatch.setattr(api_module, "r", BrokenRedis())
    res = client.post("/predict", json=payload)
    assert res.status_code == 200


def test_batch_prediction(client, payload):
    res = client.post("/predict/batch", json={"transactions": [payload, payload]})
    assert res.status_code == 200
    body = res.json()
    assert body["total"] == 2
    assert body["fraud_count"] == 0
    assert body["avg_risk_score"] == pytest.approx(0.2)


def test_batch_rejects_more_than_500(client, payload):
    res = client.post("/predict/batch", json={"transactions": [payload] * 501})
    assert res.status_code == 422


def test_update_threshold(client, api_module):
    res = client.post("/model/threshold", params={"new_threshold": 0.7})
    assert res.status_code == 200
    assert api_module.threshold == 0.7
    saved = yaml.safe_load(open(api_module.CONFIG_PATH))
    assert saved["evaluation"]["threshold"] == 0.7


@pytest.mark.parametrize("value", [0.0, 0.995, 1.5])
def test_update_threshold_out_of_range(client, value):
    res = client.post("/model/threshold", params={"new_threshold": value})
    assert res.status_code == 422


def test_model_info(client):
    body = client.get("/model/info").json()
    assert body["model_loaded"] is True
    assert body["active_rules"] == 5


def test_websocket_connect_and_ping(client):
    with client.websocket_connect("/ws/alerts") as ws:
        first = ws.receive_json()
        assert first["event"] == "connected"
        ws.send_text("ping")
        assert ws.receive_text() == "pong"
