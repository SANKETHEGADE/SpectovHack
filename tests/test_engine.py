"""Comprehensive unit tests for MemoryMesh core engine (all 6 decisions, ID reuse, cascade, as_of, ranking)."""

from __future__ import annotations

from engine import MemoryMesh
from seed_demo import seed_mesh


def test_add_creates_current_memory() -> None:
    mesh = MemoryMesh()
    dec = mesh.add("Server A", "python_version", "3.10", source="devops", context="production", valid_from="2026-01-10")

    assert dec.action == "ADD"
    assert dec.memory.id == "m1"
    assert dec.memory.status == "current"
    assert dec.memory.valid_to is None
    assert len(dec.memory.provenance) == 1


def test_reinforce_does_not_consume_new_memory_id() -> None:
    mesh = MemoryMesh()
    d1 = mesh.add("Server A", "python_version", "3.10", source="user", context="production", valid_from="2026-01-10")
    d2 = mesh.add("Server A", "python_version", "3.10", source="monitoring", context="production", valid_from="2026-01-20")
    d3 = mesh.add("Server B", "python_version", "3.12", source="devops", context="production", valid_from="2026-01-25")

    assert d1.memory.id == "m1"
    assert d2.action == "REINFORCE"
    assert d2.memory.id == "m1"
    assert d2.memory.confidence > 0.80
    assert len(d2.memory.provenance) == 2
    # Next new memory MUST receive m2, proving REINFORCE did not consume an ID
    assert d3.memory.id == "m2"
    assert len(mesh.memories) == 2


def test_replace_and_time_travel_as_of() -> None:
    mesh = MemoryMesh()
    d1 = mesh.add("Server A", "python_version", "3.10", source="devops", context="production", valid_from="2026-01-15")
    d2 = mesh.add("Server A", "python_version", "3.12", source="devops", context="production", valid_from="2026-09-01")

    assert d2.action == "REPLACE"
    assert d1.memory.status == "historical"
    assert d1.memory.valid_to == "2026-09-01"
    assert d2.memory.status == "current"

    before_mig = mesh.as_of("2026-05-01", subject="Server A")
    after_mig = mesh.as_of("2026-09-01", subject="Server A")

    assert [m.value for m in before_mig] == ["3.10"]
    assert [m.value for m in after_mig] == ["3.12"]


def test_coexist_across_contexts() -> None:
    mesh = MemoryMesh()
    d1 = mesh.add("Server A", "python_version", "3.10", context="production", valid_from="2026-01-15")
    d2 = mesh.add("Server A", "python_version", "3.13", context="staging", valid_from="2026-04-01")

    assert d2.action == "COEXIST"
    assert d1.memory.status == "current"
    assert d2.memory.status == "current"
    assert any(e.type == "COEXIST" for e in mesh.edges)

    prod_hits = mesh.retrieve("Server A python version", context="production")
    staging_hits = mesh.retrieve("Server A python version", context="staging")
    assert prod_hits[0]["memory"]["value"] == "3.10"
    assert staging_hits[0]["memory"]["value"] == "3.13"


def test_reject_stale_and_low_confidence_facts() -> None:
    mesh = MemoryMesh()
    mesh.add("Server A", "python_version", "3.12", source="admin", context="production", confidence=0.95, valid_from="2026-05-01")

    # Older date -> REJECT
    stale_dec = mesh.add("Server A", "python_version", "3.9", source="devops", context="production", confidence=0.95, valid_from="2026-02-01")
    assert stale_dec.action == "REJECT"
    assert stale_dec.memory.status == "rejected"

    # Low-confidence source -> REJECT
    rumor_dec = mesh.add("Server A", "python_version", "2.7", source="rumor", context="production", confidence=0.30, valid_from="2026-06-01")
    assert rumor_dec.action == "REJECT"
    assert rumor_dec.memory.status == "rejected"

    assert [m.value for m in mesh.as_of("2026-07-01", subject="Server A")] == ["3.12"]


def test_modify_refines_existing_memory() -> None:
    mesh = MemoryMesh()
    d1 = mesh.add("Payment Gateway", "database", "PostgreSQL 16", source="admin", context="production", valid_from="2026-05-01")
    d2 = mesh.add(
        "Payment Gateway",
        "database",
        "PostgreSQL 16 (Multi-AZ HA)",
        source="admin",
        context="production",
        valid_from="2026-06-15",
    )

    assert d2.action == "MODIFY"
    assert d1.memory.status == "historical"
    assert d2.memory.status == "current"
    assert any(e.type == "MODIFY" for e in mesh.edges)


def test_transitive_dependency_cascade_stale_risk() -> None:
    mesh = MemoryMesh()
    mesh.add("Server A", "python_version", "3.10", source="devops", valid_from="2026-01-15")
    auth = mesh.add("Auth Service", "framework", "FastAPI 0.110", source="devops", valid_from="2026-02-01", depends_on=["Server A"]).memory
    worker = mesh.add("Billing Worker", "sdk", "SDK 2.1", source="devops", valid_from="2026-02-10", depends_on=["Auth Service"]).memory

    rep = mesh.add("Server A", "python_version", "3.12", source="devops", valid_from="2026-09-01")

    assert rep.action == "REPLACE"
    assert set(rep.stale_risk_ids) == {auth.id, worker.id}
    assert auth.stale_risk is True
    assert worker.stale_risk is True
    assert any(e.type == "DEPENDS_ON" for e in mesh.edges)

    # Time-travel before replacement should NOT show stale_risk
    graph_before = mesh.graph(as_of="2026-03-01")
    auth_before = next(n for n in graph_before["nodes"] if n["id"] == auth.id)
    assert auth_before["stale_risk"] is False


def test_second_opinion_hook_called_on_ambiguous_conflict() -> None:
    mesh = MemoryMesh()
    mesh.add("API", "cache", "Redis", source="user", context="production", confidence=0.80, valid_from="2026-05-01")

    called = {"count": 0}

    def hook(incoming, existing, rule_action, rule_reason):
        called["count"] += 1
        return "COEXIST", "Hook kept both caches for active migration.", "gemini"

    dec = mesh.add(
        "API",
        "cache",
        "Memcached",
        source="devops",
        context="production",
        confidence=0.82,
        valid_from="2026-05-01",
        second_opinion_hook=hook,
    )

    assert called["count"] == 1
    assert dec.ambiguous is True
    assert dec.action == "COEXIST"
    assert dec.decided_by == "gemini"


def test_seed_mesh_runs_all_scenarios() -> None:
    mesh, results = seed_mesh()
    actions = {r["action"] for r in results}
    assert {"ADD", "REINFORCE", "COEXIST", "REJECT", "MODIFY", "REPLACE"}.issubset(actions)
    g = mesh.graph()
    assert g["summary"]["total"] >= 40
    assert g["summary"]["stale_risk"] >= 10
    assert g["summary"]["rejected"] >= 2
    assert g["summary"]["historical"] >= 3
    assert len(g["summary"]["layers_summary"]) == 16
    assert all(count >= 2 for count in g["summary"]["layers_summary"].values())
