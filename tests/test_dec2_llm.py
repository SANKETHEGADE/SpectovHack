"""Unit tests for Dec 2 Gemini parser and conflict second-opinion modules."""

from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import pytest
from google.genai import errors as genai_errors

from conflict_advisor import (
    ConflictAdvisor,
    ConflictOpinion,
    get_conflict_second_opinion,
)
from llm_parser import (
    GeminiMemoryParser,
    ParsedMemory,
    extract_with_rules,
    parse_memory_text,
)


class _StubModels:
    def __init__(self, outcomes: list[Any]) -> None:
        self._outcomes = list(outcomes)
        self.calls: list[dict[str, Any]] = []

    def generate_content(self, *, model: str, contents: str, config: Any) -> Any:
        self.calls.append({"model": model, "contents": contents, "config": config})
        if not self._outcomes:
            raise AssertionError("No more stub outcomes configured")
        nxt = self._outcomes.pop(0)
        if isinstance(nxt, BaseException):
            raise nxt
        return SimpleNamespace(text=nxt)


class _StubClient:
    def __init__(self, outcomes: list[Any]) -> None:
        self.models = _StubModels(outcomes)


@dataclass
class _DummyMemory:
    id: str
    subject: str
    attribute: str
    value: str
    context: str = "global"
    source: str = "user"
    confidence: float = 0.85
    valid_from: str = "2026-11-01"
    valid_to: str | None = None
    status: str = "current"
    depends_on: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# GeminiMemoryParser & regex/rule fallback tests
# ---------------------------------------------------------------------------


def test_parser_uses_gemini_strict_json_and_normalizes_fields() -> None:
    payload = json.dumps(
        {
            "subject": " Server A ",
            "attribute": "Python Version",
            "value": "3.12",
            "context": "production",
            "source": "devops",
            "date": "2026-12-01",
            "depends_on": ["Docker Base", "Docker Base", ""],
        }
    )
    client = _StubClient([payload])
    parser = GeminiMemoryParser(client=client, retry_backoff_seconds=0)

    outcome = parser.parse("Server A migrated to Python 3.12 in production", reference_date="2026-12-01")

    assert outcome.extractor == "gemini"
    assert outcome.attempts == 1
    assert outcome.error is None
    assert outcome.memory.model_dump() == {
        "subject": "Server A",
        "attribute": "python_version",
        "value": "3.12",
        "context": "production",
        "source": "devops",
        "date": "2026-12-01",
        "depends_on": ["Docker Base"],
    }


def test_parser_retries_on_validation_error_and_succeeds() -> None:
    bad_date_payload = json.dumps(
        {
            "subject": "Server A",
            "attribute": "python_version",
            "value": "3.12",
            "context": "global",
            "source": "user",
            "date": "not-a-date",
            "depends_on": [],
        }
    )
    good_payload = "```json\n" + json.dumps(
        {
            "subject": "Server A",
            "attribute": "python_version",
            "value": "3.12",
            "context": "global",
            "source": "user",
            "date": "2026-12-01",
            "depends_on": [],
        }
    ) + "\n```"

    client = _StubClient([bad_date_payload, good_payload])
    parser = GeminiMemoryParser(client=client, max_attempts=3, retry_backoff_seconds=0)

    outcome = parser.parse("Server A uses Python 3.12", reference_date="2026-12-01")

    assert outcome.extractor == "gemini"
    assert outcome.attempts == 2
    assert outcome.memory.date == "2026-12-01"
    assert "failed validation" in client.models.calls[1]["contents"]


def test_parser_falls_back_to_rules_when_llm_exhausts_retries() -> None:
    client = _StubClient(["{not valid json", "still bad", ""])
    parser = GeminiMemoryParser(client=client, max_attempts=3, retry_backoff_seconds=0)

    outcome = parser.parse("Server A migrated to Python 3.12", reference_date="2026-12-01")

    assert outcome.extractor == "rule_fallback"
    assert outcome.attempts == 3
    assert outcome.error is not None
    assert outcome.memory.subject == "Server A"
    assert outcome.memory.attribute == "python_version"
    assert outcome.memory.value == "3.12"
    assert outcome.memory.date == "2026-12-01"


def test_parser_stops_early_on_non_retryable_auth_error_and_uses_fallback() -> None:
    auth_err = genai_errors.ClientError(401, {"error": {"message": "Invalid API key"}}, None)
    client = _StubClient([auth_err, auth_err])
    parser = GeminiMemoryParser(client=client, max_attempts=3, retry_backoff_seconds=0)

    outcome = parser.parse("Server A uses Python 3.10", reference_date="2026-12-01")

    assert outcome.extractor == "rule_fallback"
    assert outcome.attempts == 1
    assert len(client.models.calls) == 1
    assert outcome.memory.subject == "Server A"
    assert outcome.memory.attribute == "python_version"
    assert outcome.memory.value == "3.10"


def test_parser_uses_rule_fallback_without_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    mem = parse_memory_text("Server A uses Python 3.10", reference_date="2026-12-01")

    assert isinstance(mem, ParsedMemory)
    assert mem.subject == "Server A"
    assert mem.attribute == "python_version"
    assert mem.value == "3.10"
    assert mem.date == "2026-12-01"


def test_rule_extractor_aligns_version_attributes_and_metadata() -> None:
    m1 = extract_with_rules("Server A uses Python 3.10", reference_date="2026-11-01")
    m2 = extract_with_rules(
        "Server A migrated to Python 3.12 in production on 2026-12-01, reported by devops; depends on Auth Service, Base Image",
        reference_date="2026-12-01",
    )

    assert m1.subject == m2.subject == "Server A"
    assert m1.attribute == m2.attribute == "python_version"
    assert m1.value == "3.10"
    assert m2.value == "3.12"
    assert m2.context == "production"
    assert m2.source == "devops"
    assert m2.date == "2026-12-01"
    assert m2.depends_on == ["Auth Service", "Base Image"]


def test_rule_extractor_handles_possessive_of_kv_and_arbitrary_notes() -> None:
    poss = extract_with_rules("Alice's role is Staff Engineer", reference_date=dt.date(2026, 12, 1))
    assert (poss.subject, poss.attribute, poss.value) == ("Alice", "role", "Staff Engineer")

    of_mem = extract_with_rules("The database of Billing API is PostgreSQL", reference_date="2026-12-01")
    assert (of_mem.subject, of_mem.attribute, of_mem.value) == ("Billing API", "database", "PostgreSQL")

    kv = extract_with_rules("Redis Cache: port = 6379", reference_date="2026-12-01")
    assert (kv.subject, kv.attribute, kv.value) == ("Redis Cache", "port", "6379")

    note = extract_with_rules("Deployment freeze next Friday", reference_date="2026-12-01")
    assert note.attribute == "note"
    assert note.value == "Deployment freeze next Friday"


# ---------------------------------------------------------------------------
# ConflictAdvisor second-opinion tests
# ---------------------------------------------------------------------------


def test_conflict_advisor_returns_valid_gemini_second_opinion() -> None:
    opinion_json = json.dumps(
        {
            "action": "replace",
            "reason": "The newer devops report supersedes the older Python 3.10 version in production.",
        }
    )
    client = _StubClient([opinion_json])
    advisor = ConflictAdvisor(client=client, retry_backoff_seconds=0)

    existing = _DummyMemory(
        id="m1",
        subject="Server A",
        attribute="python_version",
        value="3.10",
        context="production",
        source="user",
        valid_from="2026-11-01",
    )
    incoming = ParsedMemory(
        subject="Server A",
        attribute="python_version",
        value="3.12",
        context="production",
        source="devops",
        date="2026-12-01",
        depends_on=[],
    )

    result = advisor.advise(
        incoming,
        existing,
        rule_action="COEXIST",
        rule_reason="Different sources with similar confidence.",
    )

    assert result.decided_by == "gemini"
    assert result.action == "REPLACE"
    assert "supersedes" in result.reason
    assert result.to_decision_dict() == {"action": "REPLACE", "reason": result.reason}


def test_conflict_advisor_retries_invalid_output_then_succeeds() -> None:
    bad_action = json.dumps({"action": "MERGE", "reason": "Combine them."})
    good_action = json.dumps({"action": "COEXIST", "reason": "Different contexts: staging vs production."})
    client = _StubClient([bad_action, good_action])

    result = get_conflict_second_opinion(
        {"subject": "API", "attribute": "database", "value": "SQLite", "context": "staging"},
        [{"subject": "API", "attribute": "database", "value": "PostgreSQL", "context": "production"}],
        rule_action="COEXIST",
        rule_reason="Context mismatch.",
        client=client,
        max_attempts=2,
    )

    assert result.decided_by == "gemini"
    assert result.attempts == 2
    assert result.action == "COEXIST"


def test_conflict_advisor_rules_override_when_llm_output_invalid() -> None:
    invalid_outputs = [
        json.dumps({"action": "DESTROY", "reason": "Bad enum"}),
        json.dumps({"action": "REPLACE", "reason": "   "}),
    ]
    client = _StubClient(invalid_outputs)
    advisor = ConflictAdvisor(client=client, max_attempts=2, retry_backoff_seconds=0)

    result = advisor.advise(
        {"subject": "Server A", "attribute": "python_version", "value": "3.12"},
        {"subject": "Server A", "attribute": "python_version", "value": "3.10"},
        rule_action="MODIFY",
        rule_reason="Rule fallback: partial update with equal confidence.",
    )

    assert result.decided_by == "rules_override"
    assert result.action == "MODIFY"
    assert result.reason == "Rule fallback: partial update with equal confidence."
    assert result.error is not None


def test_conflict_advisor_rules_override_on_api_error_or_missing_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    no_key_res = get_conflict_second_opinion(
        {"subject": "Server A", "attribute": "region", "value": "us-east-1"},
        {"subject": "Server A", "attribute": "region", "value": "eu-west-1"},
        rule_action="REJECT",
        rule_reason="Low confidence source.",
    )
    assert no_key_res.decided_by == "rules_override"
    assert no_key_res.attempts == 0
    assert no_key_res.action == "REJECT"

    err_client = _StubClient([RuntimeError("network timeout")])
    err_res = ConflictAdvisor(client=err_client, max_attempts=1, retry_backoff_seconds=0).advise(
        {"subject": "Server A", "attribute": "region", "value": "us-east-1"},
        {"subject": "Server A", "attribute": "region", "value": "eu-west-1"},
        rule_action="COEXIST",
        rule_reason="Ambiguous conflict.",
    )
    assert err_res.decided_by == "rules_override"
    assert err_res.action == "COEXIST"
    assert "network timeout" in (err_res.error or "")


def test_conflict_opinion_schema_rejects_unknown_action() -> None:
    with pytest.raises(Exception):
        ConflictOpinion(action="INVALID", reason="nope")  # type: ignore[arg-type]
