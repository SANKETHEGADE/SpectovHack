"""API and SQLite persistence tests for MemoryMesh FastAPI backend."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app import create_app
from conflict_advisor import ConflictAdvisor
from llm_parser import GeminiMemoryParser


def _make_offline_client(tmp_path: Path) -> TestClient:
    db_file = tmp_path / "test_memorymesh.db"
    # Force empty API key so tests never depend on external network/env
    parser = GeminiMemoryParser(api_key="", retry_backoff_seconds=0)
    parser._api_key = None
    advisor = ConflictAdvisor(api_key="", retry_backoff_seconds=0)
    advisor._api_key = None
    app = create_app(db_path=db_file, parser=parser, advisor=advisor)
    return TestClient(app)


def test_seed_graph_as_of_retrieve_decisions_and_persistence(tmp_path: Path) -> None:
    db_file = tmp_path / "persist.db"
    client = _make_offline_client(tmp_path)

    root_res = client.get("/")
    assert root_res.status_code == 200
    assert root_res.json()["status"] == "ok"

    seed_res = client.post("/seed")
    assert seed_res.status_code == 200
    seed_data = seed_res.json()
    assert seed_data["seeded"] == 45
    assert seed_data["graph"]["summary"]["stale_risk"] >= 10
    assert len(seed_data["graph"]["summary"]["layers_summary"]) == 16
    assert any(d["decided_by"] == "pytorch_net" for d in seed_data["decisions"])

    # Time-travel as of 2026-03-15 -> Server A is 3.10
    as_of_mar = client.get("/as_of", params={"date": "2026-03-15", "subject": "Server A"})
    assert as_of_mar.status_code == 200
    assert [m["value"] for m in as_of_mar.json()["memories"]] == ["3.10"]

    # Context-aware retrieval
    ret_prod = client.get("/retrieve", params={"query": "Server A python version", "context": "production"})
    assert ret_prod.status_code == 200
    assert ret_prod.json()["results"][0]["memory"]["value"] == "3.12"

    ret_stage = client.get("/retrieve", params={"query": "Server A python version", "context": "staging"})
    assert ret_stage.status_code == 200
    assert ret_stage.json()["results"][0]["memory"]["value"] == "3.13"

    # Provenance history on Server A (m7: created -> reinforced -> superseded)
    prov_res = client.get("/memory/m7/provenance")
    assert prov_res.status_code == 200
    events = [p["event"] for p in prov_res.json()["provenance"]]
    assert "created" in events
    assert "reinforced" in events
    assert "superseded" in events

    # Audit log
    dec_res = client.get("/decisions")
    assert dec_res.status_code == 200
    assert dec_res.json()["count"] == 45
    assert any(d["extractor"] == "pytorch_nl_net" for d in dec_res.json()["decisions"])

    # Test POST /memory with plain text
    post_res = client.post(
        "/memory",
        json={"text": "Gateway uses Redis 7 in production on 2026-10-01", "use_llm": False},
    )
    assert post_res.status_code == 200
    assert post_res.json()["action"] == "ADD"
    assert post_res.json()["memory"]["subject"] == "Gateway"

    # Reload a fresh app pointing at the same SQLite file to verify durability
    parser = GeminiMemoryParser(api_key="", retry_backoff_seconds=0)
    parser._api_key = None
    advisor = ConflictAdvisor(api_key="", retry_backoff_seconds=0)
    advisor._api_key = None
    # Note: _make_offline_client created test_memorymesh.db; test persistence on its db path:
    reloaded = TestClient(create_app(db_path=tmp_path / "test_memorymesh.db", parser=parser, advisor=advisor))
    health = reloaded.get("/health").json()
    assert health["decisions"] == 46
    assert db_file.exists() is False  # sanity check only test_memorymesh.db used

    # Benchmark evaluation endpoint (50 cases + TF-IDF RAG + OOD PyTorch)
    eval_res = reloaded.get("/evaluate")
    assert eval_res.status_code == 200
    eval_data = eval_res.json()
    assert eval_data["total_cases"] == 50
    assert eval_data["mesh_accuracy"] >= 94.0

    # Reset clears everything
    reset_res = reloaded.post("/reset")
    assert reset_res.status_code == 200
    assert reloaded.get("/health").json()["memories"] == 0
