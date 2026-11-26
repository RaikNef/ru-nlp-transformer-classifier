from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["classes"] == 11


def test_classify_economy_text():
    text = "Центробанк России сохранил ключевую ставку на фоне замедления инфляции и роста курса рубля."
    r = client.post("/classify", json={"text": text})
    assert r.status_code == 200
    body = r.json()
    assert body["label"] == "economy"
    assert body["confidence"] > 0.5
    assert len(body["top3"]) == 3


def test_classify_sports_text():
    text = "Сборная выиграла финальный матч чемпионата мира по хоккею со счетом 4:2."
    r = client.post("/classify", json={"text": text})
    assert r.status_code == 200
    assert r.json()["label"] == "sports"


def test_rejects_empty_text():
    r = client.post("/classify", json={"text": "hi"})
    assert r.status_code == 422
