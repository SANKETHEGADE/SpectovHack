"""Tests for the trained local ML conflict classifier, synonym matching, and RAG context-pack endpoints."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app import create_app
from conflict_advisor import ConflictAdvisor
from conflict_classifier import LocalConflictClassifier, train_and_save_classifier
from engine import MemoryMesh
from llm_parser import GeminiMemoryParser


def test_local_classifier_trains_and_predicts_all_classes(tmp_path: Path) -> None:
    model_file = tmp_path / "conflict_model.joblib"
    meta = train_and_save_classifier(model_file)

    assert meta["dataset_size"] == 270
    assert meta["test_accuracy"] >= 0.90
    assert meta["test_macro_f1"] >= 0.90

    clf = LocalConflictClassifier(model_file)

    # Different context -> COEXIST
    pred_coexist = clf.predict(
        {"value": "3.13", "context": "staging", "date": "2026-04-01", "confidence": 0.88, "source": "devops"},
        {"value": "3.10", "context": "production", "date": "2026-01-15", "confidence": 0.90, "source": "devops"},
    )
    assert pred_coexist["action"] == "COEXIST"

    # Newer value in same context -> REPLACE
    pred_replace = clf.predict(
        {"value": "3.12", "context": "production", "date": "2026-09-01", "confidence": 0.95, "source": "devops"},
        {"value": "3.10", "context": "production", "date": "2026-01-15", "confidence": 0.90, "source": "devops"},
    )
    assert pred_replace["action"] == "REPLACE"

    # Low-confidence rumor -> REJECT
    pred_reject = clf.predict(
        {"value": "2.7", "context": "production", "date": "2026-04-10", "confidence": 0.25, "source": "rumor"},
        {"value": "3.10", "context": "production", "date": "2026-01-15", "confidence": 0.95, "source": "admin"},
    )
    assert pred_reject["action"] == "REJECT"


def test_synonym_equivalence_and_query_expansion_in_engine() -> None:
    mesh = MemoryMesh()
    d1 = mesh.add("Payment Gateway", "database", "PostgreSQL 16", source="user", context="production", valid_from="2026-05-01")
    d2 = mesh.add("Payment Gateway", "database", "Postgres 16", source="devops", context="production", valid_from="2026-05-02")

    # Paraphrase "Postgres 16" reinforces "PostgreSQL 16" without creating a new memory ID
    assert d2.action == "REINFORCE"
    assert d2.memory.id == d1.memory.id

    # Query expansion: "What DB does Payment Gateway run?" matches attribute "database"
    hits = mesh.retrieve("What DB does Payment Gateway run?", context="production")
    assert len(hits) == 1
    assert hits[0]["memory"]["value"] == "PostgreSQL 16"


def test_model_info_and_context_pack_endpoints(tmp_path: Path) -> None:
    parser = GeminiMemoryParser(api_key="", retry_backoff_seconds=0)
    parser._api_key = None
    advisor = ConflictAdvisor(api_key="", retry_backoff_seconds=0)
    advisor._api_key = None
    clf = LocalConflictClassifier(tmp_path / "m.joblib")

    client = TestClient(
        create_app(
            db_path=tmp_path / "api.db",
            parser=parser,
            advisor=advisor,
            ml_classifier=clf,
        )
    )

    info_res = client.get("/model-info")
    assert info_res.status_code == 200
    assert info_res.json()["local_ml_model"]["test_accuracy"] >= 0.90

    client.post("/seed")
    pack_res = client.get("/context-pack", params={"query": "Server A runtime", "context": "production"})
    assert pack_res.status_code == 200
    pack = pack_res.json()
    assert "Active Verified Facts:" in pack["prompt_block"]
    assert "3.12" in pack["prompt_block"]
    assert len(pack["excluded_conflicts"]) >= 1

    # Ambiguous same-date conflict uses Local ML when Gemini key is absent
    client.post(
        "/memory",
        json={"subject": "Cache", "attribute": "engine", "value": "Redis", "context": "global", "source": "team_a", "date": "2026-06-01", "confidence": 0.80, "use_llm": False},
    )
    amb_res = client.post(
        "/memory",
        json={"subject": "Cache", "attribute": "engine", "value": "Memcached", "context": "global", "source": "team_b", "date": "2026-06-01", "confidence": 0.80, "use_llm": False},
    )
    assert amb_res.status_code == 200
    assert amb_res.json()["ambiguous"] is True
    assert amb_res.json()["decided_by"] in ("pytorch_net", "local_ml", "rules_override")
