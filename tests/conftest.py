import numpy as np
import pytest
from fastapi.testclient import TestClient


class FakeModel:
    """Keras modelinin yerine gecer: sabit bir skor dondurur, aldigi girdiyi saklar."""

    def __init__(self, score=0.2):
        self.score = score
        self.last_input = None

    def predict(self, x, verbose=0):
        self.last_input = np.array(x)
        return np.array([[self.score]])


class FakePipeline:
    def __init__(self, parent):
        self.parent = parent
        self.ops = []

    def __getattr__(self, name):
        def method(*args, **kwargs):
            self.ops.append((name, args))
            return self
        return method

    def execute(self):
        self.parent.executed.extend(self.ops)
        return []


class FakeRedis:
    """Gercek Redis sunucusu olmadan testlerin calismasi icin."""

    def __init__(self):
        self.executed = []

    def pipeline(self):
        return FakePipeline(self)


@pytest.fixture
def api_module(monkeypatch, tmp_path):
    import api

    cfg = tmp_path / "config.yaml"
    cfg.write_text("evaluation:\n  default_threshold: 0.5\n")

    monkeypatch.setattr(api, "CONFIG_PATH", str(cfg))
    monkeypatch.setattr(api, "r", FakeRedis())
    monkeypatch.setattr(api, "model", FakeModel(0.2))
    monkeypatch.setattr(api, "threshold", 0.5)
    return api


@pytest.fixture
def client(api_module):
    return TestClient(api_module.app)


@pytest.fixture
def payload():
    return {
        "amount": 125.5,
        "time": 43200,
        "v_features": [float(i) for i in range(28)],
    }
