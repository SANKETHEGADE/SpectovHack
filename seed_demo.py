"""Deterministic scripted scenarios for MemoryMesh (Replace, Coexist, Reject, Modify, Cascade, Reinforce).

Never depends on live LLM calls so demos and UI resets are 100% reliable.
"""

from __future__ import annotations

from typing import Any

from engine import MemoryMesh

DEMO_SCENARIOS: list[dict[str, Any]] = [
    # Scenario 1: REPLACE + Dependency Cascade setup
    {
        "scenario": "Replace & Cascade Setup",
        "input_text": "Server A uses Python 3.10 in production on 2026-01-15, reported by devops.",
        "subject": "Server A",
        "attribute": "python_version",
        "value": "3.10",
        "context": "production",
        "source": "devops",
        "date": "2026-01-15",
        "confidence": 0.90,
        "depends_on": [],
    },
    {
        "scenario": "Dependency Setup (Auth Service)",
        "input_text": "Auth Service uses FastAPI 0.110 in production on 2026-02-01; depends on Server A.",
        "subject": "Auth Service",
        "attribute": "framework",
        "value": "FastAPI 0.110",
        "context": "production",
        "source": "devops",
        "date": "2026-02-01",
        "confidence": 0.90,
        "depends_on": ["Server A"],
    },
    {
        "scenario": "Transitive Dependency Setup (Billing Worker)",
        "input_text": "Billing Worker runs Python SDK 2.1 in production on 2026-02-10; depends on Auth Service.",
        "subject": "Billing Worker",
        "attribute": "sdk_version",
        "value": "Python SDK 2.1",
        "context": "production",
        "source": "devops",
        "date": "2026-02-10",
        "confidence": 0.88,
        "depends_on": ["Auth Service"],
    },
    # Scenario 2: REINFORCE (corroboration without creating a new memory ID)
    {
        "scenario": "Reinforce",
        "input_text": "Monitoring confirms Server A uses Python 3.10 in production on 2026-03-05.",
        "subject": "Server A",
        "attribute": "python_version",
        "value": "3.10",
        "context": "production",
        "source": "monitoring",
        "date": "2026-03-05",
        "confidence": 0.92,
        "depends_on": [],
    },
    # Scenario 3: COEXIST across contexts (production vs staging)
    {
        "scenario": "Coexist",
        "input_text": "Server A uses Python 3.13 in staging on 2026-04-01, reported by devops.",
        "subject": "Server A",
        "attribute": "python_version",
        "value": "3.13",
        "context": "staging",
        "source": "devops",
        "date": "2026-04-01",
        "confidence": 0.88,
        "depends_on": [],
    },
    # Scenario 4: REJECT (low-confidence / rumor contradiction)
    {
        "scenario": "Reject",
        "input_text": "Rumor says Server A uses Python 2.7 in production on 2026-04-10.",
        "subject": "Server A",
        "attribute": "python_version",
        "value": "2.7",
        "context": "production",
        "source": "rumor",
        "date": "2026-04-10",
        "confidence": 0.30,
        "depends_on": [],
    },
    # Scenario 5: MODIFY (refines an existing fact with more specific detail)
    {
        "scenario": "Modify Setup",
        "input_text": "Payment Gateway uses PostgreSQL 16 in production on 2026-05-01, reported by admin.",
        "subject": "Payment Gateway",
        "attribute": "database",
        "value": "PostgreSQL 16",
        "context": "production",
        "source": "admin",
        "date": "2026-05-01",
        "confidence": 0.95,
        "depends_on": [],
    },
    {
        "scenario": "Modify",
        "input_text": "Payment Gateway uses PostgreSQL 16 (Multi-AZ HA) in production on 2026-06-15, reported by admin.",
        "subject": "Payment Gateway",
        "attribute": "database",
        "value": "PostgreSQL 16 (Multi-AZ HA)",
        "context": "production",
        "source": "admin",
        "date": "2026-06-15",
        "confidence": 0.96,
        "depends_on": [],
    },
    # Scenario 6: REPLACE + Transitive Dependency Cascade (Server A 3.10 -> 3.12 marks Auth Service & Billing Worker stale_risk)
    {
        "scenario": "Replace & Cascade Trigger",
        "input_text": "Server A migrated to Python 3.12 in production on 2026-09-01, reported by devops.",
        "subject": "Server A",
        "attribute": "python_version",
        "value": "3.12",
        "context": "production",
        "source": "devops",
        "date": "2026-09-01",
        "confidence": 0.95,
        "depends_on": [],
    },
]


def seed_mesh(mesh: MemoryMesh | None = None) -> tuple[MemoryMesh, list[dict[str, Any]]]:
    """Load all deterministic demo scenarios into a fresh or provided MemoryMesh."""
    target = mesh if mesh is not None else MemoryMesh()
    results: list[dict[str, Any]] = []

    for item in DEMO_SCENARIOS:
        decision = target.add(
            subject=item["subject"],
            attribute=item["attribute"],
            value=item["value"],
            source=item["source"],
            context=item["context"],
            confidence=item["confidence"],
            valid_from=item["date"],
            depends_on=item["depends_on"],
            input_text=item["input_text"],
            parsed={
                "subject": item["subject"],
                "attribute": item["attribute"],
                "value": item["value"],
                "context": item["context"],
                "source": item["source"],
                "date": item["date"],
                "depends_on": list(item["depends_on"]),
            },
            extractor="seed_script",
        )
        out = decision.to_dict()
        out["scenario"] = item["scenario"]
        results.append(out)

    return target, results
