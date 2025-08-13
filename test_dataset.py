from fastapi.testclient import TestClient

from dataset import LABELS, build, split
from evaluate import markdown, run
from serve import app


def test_dataset_balanceado_e_reprodutivel():
    rows = build()
    assert {r["label"] for r in rows} == set(LABELS) and rows == build()
    assert [len(p) for p in split(rows)] == [480, 120]


def test_modelo_supera_a_regra():
    results = run()
    assert results["tfidf"]["acc"] > results["regra"]["acc"]
    assert "F1 macro" in markdown(results)


def test_api():
    r = TestClient(app).post("/classify", json={"text": "esqueci a senha"}).json()
    assert r["label"] == "acesso"
