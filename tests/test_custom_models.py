"""Tests for the self-trained NL attribute/context extractor and multi-model conflict benchmark."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app import create_app
from conflict_advisor import ConflictAdvisor
from conflict_classifier import LocalConflictClassifier
from llm_parser import GeminiMemoryParser
from nl_extractor_model import LocalMemoryExtractor, train_and_save_nl_extractor
from torch_conflict_net import TorchConflictResolver
from torch_nl_net import TorchNLExtractor


def test_nl_extractor_trains_and_predicts_paraphrased_attributes(tmp_path: Path) -> None:
    model_file = tmp_path / "nl_extractor.joblib"
    meta = train_and_save_nl_extractor(model_file)

    assert meta["attribute_test_accuracy"] >= 0.90
    assert meta["context_test_accuracy"] >= 0.85

    extractor = LocalMemoryExtractor(model_file)

    # Paraphrase where regex alone might fall back to generic 'technology' -> ML predicts python_version
    parsed, preds = extractor.parse(
        "Server A switched over to Python 3.12 on prod",
        reference_date="2026-12-02",
    )
    assert parsed.subject == "Server A"
    assert parsed.attribute == "python_version"
    assert parsed.value == "3.12"
    assert parsed.context == "production"
    assert preds["attribute"] == "python_version"

    parsed_db, preds_db = extractor.parse(
        "Payment Gateway moved onto PostgreSQL in production",
        reference_date="2026-12-02",
    )
    assert parsed_db.subject == "Payment Gateway"
    assert parsed_db.attribute == "database"
    assert parsed_db.context == "production"
    assert preds_db["attribute"] == "database"

    parsed_role, preds_role = extractor.parse(
        "Alice got promoted to Staff Engineer at work",
        reference_date="2026-12-02",
    )
    assert parsed_role.attribute == "role"
    assert preds_role["attribute"] == "role"


def test_custom_model_api_runs_zero_api_key_mode(tmp_path: Path) -> None:
    parser = GeminiMemoryParser(api_key="", retry_backoff_seconds=0)
    parser._api_key = None
    advisor = ConflictAdvisor(api_key="", retry_backoff_seconds=0)
    advisor._api_key = None
    clf = LocalConflictClassifier(tmp_path / "clf.joblib")
    nl = LocalMemoryExtractor(tmp_path / "nl.joblib")

    client = TestClient(
        create_app(
            db_path=tmp_path / "custom.db",
            parser=parser,
            advisor=advisor,
            ml_classifier=clf,
            nl_extractor=nl,
        )
    )

    info = client.get("/model-info").json()
    assert info["mode"] == "self_trained_deep_learning"
    assert info["total_neural_parameters"] >= 7_000_000
    assert info["total_neural_layers"] >= 75
    assert len(info["local_ml_model"]["model_comparison"]) == 4
    assert info["local_nl_model"]["attribute_test_accuracy"] >= 0.90

    res = client.post(
        "/memory",
        json={"text": "Server A uses Python 3.10 on prod on 2026-01-15"},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["extractor"] == "pytorch_nl_net"
    assert body["memory"]["attribute"] == "python_version"
    assert body["memory"]["context"] == "production"

    # Layer filtering on seeded 16-layer graph
    client.post("/seed")
    l1 = client.get("/graph", params={"layer": "L1_cloud"}).json()
    assert l1["summary"]["total"] >= 2
    assert all(n["layer"] == "L1_cloud" for n in l1["nodes"])


def test_pytorch_deep_models_loaded_and_accurate() -> None:
    deep_conflict = TorchConflictResolver()
    deep_nl = TorchNLExtractor()

    assert deep_conflict.metadata["trainable_parameters"] >= 3_400_000
    assert deep_conflict.metadata["test_accuracy"] >= 0.95
    assert deep_nl.metadata["trainable_parameters"] >= 3_800_000
    assert deep_nl.metadata["attribute_test_accuracy"] >= 0.85

    pred = deep_conflict.predict(
        {"value": "3.12", "context": "production", "date": "2026-09-01", "confidence": 0.95, "source": "devops"},
        {"value": "3.10", "context": "production", "date": "2026-01-15", "confidence": 0.90, "source": "devops"},
    )
    assert pred["action"] == "REPLACE"
    assert 0.0 <= pred["certainty"] <= 1.0

    nl_parsed, nl_preds = deep_nl.parse("Server A switched over to Python 3.12 on prod", reference_date="2026-12-02")
    assert nl_parsed.subject == "Server A"
    assert nl_parsed.attribute == "python_version"
    assert nl_preds["intent"] == "migration"
