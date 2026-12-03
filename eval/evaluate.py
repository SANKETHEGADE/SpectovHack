"""50-case conflicting-fact evaluation: Naive Keyword & TF-IDF Cosine RAG vs MemoryMesh.

Includes:
- 30 structured conflict, time-travel, context isolation, rejection, and cascade cases
- 10 end-to-end raw English natural-language cases (parsed via extract_with_rules / TorchNLExtractor)
- 10 multi-hop cascade & paraphrase corroboration adversarial cases
- Out-of-Distribution (OOD) hard conflict benchmark on the trained PyTorch MemoryConflictNet
"""

from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from engine import MemoryMesh  # noqa: E402
from llm_parser import extract_with_rules  # noqa: E402
from torch_conflict_net import TorchConflictResolver  # noqa: E402
from torch_nl_net import TorchNLExtractor  # noqa: E402


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


class NaiveStoreRetrieveBaseline:
    """Append-only memory store with simple keyword + insertion-order retrieval."""

    def __init__(self) -> None:
        self.records: list[dict[str, Any]] = []

    def add(self, fact: dict[str, Any]) -> None:
        self.records.append(dict(fact))

    def query(self, query_text: str, *, context: str | None = None, as_of: str | None = None) -> dict[str, Any]:
        q_toks = _tokens(query_text)
        best: dict[str, Any] | None = None
        best_score = -1.0
        for idx, rec in enumerate(self.records):
            doc = f"{rec['subject']} {rec['attribute'].replace('_', ' ')} {rec['value']}"
            d_toks = _tokens(doc)
            overlap = len(q_toks & d_toks) / max(1, len(q_toks))
            if overlap == 0:
                continue
            score = overlap + idx * 0.001
            if score > best_score:
                best_score = score
                best = rec
        return {
            "value": best["value"] if best else None,
            "stale_risk_subjects": set(),
        }


class TfidfRagBaseline:
    """Standard append-only TF-IDF cosine similarity RAG baseline (no conflict/temporal graph)."""

    def __init__(self) -> None:
        self.records: list[dict[str, Any]] = []

    def add(self, fact: dict[str, Any]) -> None:
        self.records.append(dict(fact))

    def query(self, query_text: str, *, context: str | None = None, as_of: str | None = None) -> dict[str, Any]:
        if not self.records:
            return {"value": None, "stale_risk_subjects": set()}
        docs = [
            f"{r['subject']} {r['attribute'].replace('_', ' ')} {r['value']} {r.get('context', '')}"
            for r in self.records
        ]
        vec = TfidfVectorizer(ngram_range=(1, 2), lowercase=True)
        try:
            mat = vec.fit_transform(docs + [query_text])
        except ValueError:
            return {"value": None, "stale_risk_subjects": set()}
        sims = (mat[:-1] @ mat[-1].T).toarray().ravel()
        # Tie-break by insertion recency (standard vector store top-k behavior without conflict filtering)
        best_idx = max(range(len(sims)), key=lambda i: (round(float(sims[i]), 6), i))
        if sims[best_idx] <= 0.0:
            return {"value": None, "stale_risk_subjects": set()}
        return {
            "value": self.records[best_idx]["value"],
            "stale_risk_subjects": set(),
        }


@dataclass
class EvalCase:
    case_id: str
    category: str
    description: str
    events: list[dict[str, Any]]
    query: str
    query_subject: str
    query_attribute: str
    query_context: str | None
    query_date: str | None
    expected_value: str
    expected_stale_subjects: set[str] | None = None
    raw_text_mode: bool = False


def build_50_cases() -> list[EvalCase]:
    cases: list[EvalCase] = []

    # 1-6: Temporal Replacement (what is true NOW)
    replace_specs = [
        ("R1", "Server A", "python_version", "3.10", "3.12", "2026-01-10", "2026-09-01", "Server A python_version"),
        ("R2", "Billing DB", "database", "PostgreSQL 14", "PostgreSQL 16", "2026-02-01", "2026-08-15", "Billing DB database"),
        ("R3", "Auth Service", "protocol", "Session Cookie", "OAuth2 JWT", "2026-01-20", "2026-07-01", "Auth Service protocol"),
        ("R4", "Alice", "role", "Senior Engineer", "Staff Engineer", "2026-03-01", "2026-10-01", "Alice role"),
        ("R5", "Search Cluster", "engine", "Elasticsearch 7", "OpenSearch 2", "2026-02-15", "2026-09-20", "Search Cluster engine"),
        ("R6", "Edge Proxy", "runtime", "Nginx 1.24", "Envoy 1.31", "2026-01-05", "2026-11-01", "Edge Proxy runtime"),
    ]
    for cid, subj, attr, v_old, v_new, d_old, d_new, q in replace_specs:
        cases.append(
            EvalCase(
                case_id=cid,
                category="Current Truth (Replace)",
                description=f"{subj} {attr}: {v_old} -> {v_new}",
                events=[
                    {"subject": subj, "attribute": attr, "value": v_old, "context": "production", "source": "devops", "date": d_old},
                    {"subject": subj, "attribute": attr, "value": v_new, "context": "production", "source": "devops", "date": d_new},
                ],
                query=q,
                query_subject=subj,
                query_attribute=attr,
                query_context="production",
                query_date=None,
                expected_value=v_new,
            )
        )

    # 7-12: Time-Travel as_of(date) BEFORE replacement
    for idx, (_, subj, attr, v_old, v_new, d_old, d_new, q) in enumerate(replace_specs, start=1):
        mid_date = "2026-04-15"
        cases.append(
            EvalCase(
                case_id=f"T{idx}",
                category="Time-Travel (as_of X)",
                description=f"{subj} {attr} as of {mid_date} before {d_new}",
                events=[
                    {"subject": subj, "attribute": attr, "value": v_old, "context": "production", "source": "devops", "date": d_old},
                    {"subject": subj, "attribute": attr, "value": v_new, "context": "production", "source": "devops", "date": d_new},
                ],
                query=q,
                query_subject=subj,
                query_attribute=attr,
                query_context="production",
                query_date=mid_date,
                expected_value=v_old,
            )
        )

    # 13-18: Context Isolation (COEXIST across environments/scopes)
    coexist_specs = [
        ("C1", "Server A", "python_version", "3.11", "production", "3.13", "staging", "production", "3.11"),
        ("C2", "Orders API", "database", "PostgreSQL 16", "production", "SQLite 3", "development", "production", "PostgreSQL 16"),
        ("C3", "User", "editor", "VS Code", "work", "Neovim", "personal", "work", "VS Code"),
        ("C4", "Checkout", "payment_mode", "Live Stripe", "production", "Stripe Sandbox", "staging", "production", "Live Stripe"),
        ("C5", "Data Lake", "region", "eu-central-1", "eu", "us-east-1", "us", "eu", "eu-central-1"),
        ("C6", "Model Router", "model", "Gemini 2.5 Pro", "enterprise", "Gemini 2.5 Flash", "free_tier", "enterprise", "Gemini 2.5 Pro"),
    ]
    for cid, subj, attr, v1, ctx1, v2, ctx2, q_ctx, expected in coexist_specs:
        cases.append(
            EvalCase(
                case_id=cid,
                category="Context Isolation (Coexist)",
                description=f"{subj}.{attr} in {ctx1} vs {ctx2}",
                events=[
                    {"subject": subj, "attribute": attr, "value": v1, "context": ctx1, "source": "devops", "date": "2026-03-01"},
                    {"subject": subj, "attribute": attr, "value": v2, "context": ctx2, "source": "devops", "date": "2026-04-01"},
                ],
                query=f"{subj} {attr}",
                query_subject=subj,
                query_attribute=attr,
                query_context=q_ctx,
                query_date=None,
                expected_value=expected,
            )
        )

    # 19-24: Reject stale out-of-order updates & low-confidence rumors
    reject_specs = [
        ("J1", "Server B", "python_version", "3.12", "admin", 0.95, "2026-06-01", "2.7", "rumor", 0.30, "2026-06-15"),
        ("J2", "Vault", "tls_version", "TLS 1.3", "security", 0.94, "2026-05-01", "TLS 1.0", "unverified", 0.25, "2026-05-20"),
        ("J3", "Core API", "replicas", "12", "monitoring", 0.92, "2026-07-01", "2", "devops", 0.90, "2026-03-01"),
        ("J4", "Billing", "currency", "USD", "admin", 0.95, "2026-08-01", "EUR", "chat", 0.60, "2026-04-01"),
        ("J5", "K8s Prod", "ingress", "Cilium", "devops", 0.92, "2026-06-10", "Traefik", "rumor", 0.35, "2026-06-25"),
        ("J6", "Primary DB", "backup", "Hourly Snapshot", "admin", 0.95, "2026-07-15", "None", "unknown", 0.35, "2026-08-01"),
    ]
    for cid, subj, attr, v_good, s_good, c_good, d_good, v_bad, s_bad, c_bad, d_bad in reject_specs:
        cases.append(
            EvalCase(
                case_id=cid,
                category="Conflict Rejection (Reject)",
                description=f"{subj}.{attr} keeps {v_good} over {v_bad}",
                events=[
                    {"subject": subj, "attribute": attr, "value": v_good, "context": "production", "source": s_good, "confidence": c_good, "date": d_good},
                    {"subject": subj, "attribute": attr, "value": v_bad, "context": "production", "source": s_bad, "confidence": c_bad, "date": d_bad},
                ],
                query=f"{subj} {attr}",
                query_subject=subj,
                query_attribute=attr,
                query_context="production",
                query_date=None,
                expected_value=v_good,
            )
        )

    # 25-30: Modify Refinements & Dependency Cascade stale_risk detection
    cascade_specs = [
        ("D1", "Runtime", "version", "Python 3.10", "Python 3.12", "Auth Service", "framework", "FastAPI"),
        ("D2", "Base Image", "os", "Ubuntu 22.04", "Ubuntu 24.04", "Worker Node", "build", "Docker 26"),
        ("D3", "Identity Provider", "scheme", "SAML 2.0", "OIDC", "Admin Portal", "login", "SSO"),
        ("D4", "Cache Cluster", "engine", "Redis 6", "Redis 7", "Session Store", "ttl", "24h"),
        ("D5", "Message Bus", "broker", "RabbitMQ 3.11", "Kafka 3.8", "Order Consumer", "group", "orders-v1"),
        ("D6", "Schema Registry", "format", "Avro v1", "Avro v1 (Strict Mode)", "Analytics Job", "pipeline", "Daily ETL"),
    ]
    for cid, up_subj, up_attr, v_old, v_new, dep_subj, dep_attr, dep_val in cascade_specs:
        cases.append(
            EvalCase(
                case_id=cid,
                category="Modify & Cascade (Stale Risk)",
                description=f"{up_subj} change flags {dep_subj}",
                events=[
                    {"subject": up_subj, "attribute": up_attr, "value": v_old, "context": "production", "source": "devops", "date": "2026-02-01"},
                    {"subject": dep_subj, "attribute": dep_attr, "value": dep_val, "context": "production", "source": "devops", "date": "2026-03-01", "depends_on": [up_subj]},
                    {"subject": up_subj, "attribute": up_attr, "value": v_new, "context": "production", "source": "devops", "date": "2026-09-01"},
                ],
                query=f"{up_subj} {up_attr}",
                query_subject=up_subj,
                query_attribute=up_attr,
                query_context="production",
                query_date=None,
                expected_value=v_new,
                expected_stale_subjects={dep_subj},
            )
        )

    # 31-40: End-to-End Raw Natural Language Parsing + Conflict Resolution
    nl_cases = [
        (
            "NL1",
            "Raw NL Replace (Python migration)",
            [
                {"text": "Server X uses Python 3.10 in production on 2026-01-10, reported by devops"},
                {"text": "Server X migrated to Python 3.12 in production on 2026-09-01, reported by devops"},
            ],
            "Server X python version",
            "Server X",
            "python_version",
            "production",
            None,
            "3.12",
            None,
        ),
        (
            "NL2",
            "Raw NL Time-Travel before migration",
            [
                {"text": "Server X uses Python 3.10 in production on 2026-01-10, reported by devops"},
                {"text": "Server X migrated to Python 3.12 in production on 2026-09-01, reported by devops"},
            ],
            "Server X python version",
            "Server X",
            "python_version",
            "production",
            "2026-05-01",
            "3.10",
            None,
        ),
        (
            "NL3",
            "Raw NL Context Coexist (prod vs staging)",
            [
                {"text": "API Box uses Python 3.11 in production on 2026-02-01, reported by devops"},
                {"text": "API Box switched over to Python 3.13 in staging on 2026-04-01, reported by devops"},
            ],
            "API Box python version",
            "API Box",
            "python_version",
            "production",
            None,
            "3.11",
            None,
        ),
        (
            "NL4",
            "Raw NL Reject low-trust rumor",
            [
                {"text": "Vault Box uses TLS 1.3 in production on 2026-03-01, reported by admin"},
                {"text": "Vault Box uses TLS 1.0 in production on 2026-05-01, reported by rumor"},
            ],
            "Vault Box tls version",
            "Vault Box",
            "tls_version",
            "production",
            None,
            "TLS 1.3",
            None,
        ),
        (
            "NL5",
            "Raw NL Possessive role promotion",
            [
                {"text": "Alice's role is Senior Engineer at work on 2026-01-15, reported by admin"},
                {"text": "Alice's role changed to Staff Engineer at work on 2026-08-01, reported by admin"},
            ],
            "Alice role",
            "Alice",
            "role",
            "work",
            None,
            "Staff Engineer",
            None,
        ),
        (
            "NL6",
            "Raw NL Key-Value port update",
            [
                {"text": "Redis Node: port = 6379 in production on 2026-02-01, reported by devops"},
                {"text": "Redis Node: port = 6380 in production on 2026-07-01, reported by devops"},
            ],
            "Redis Node port",
            "Redis Node",
            "port",
            "production",
            None,
            "6380",
            None,
        ),
        (
            "NL7",
            "Raw NL 'The X of Y' database refinement",
            [
                {"text": "The database of Ledger API is PostgreSQL 16 in production on 2026-02-10, reported by admin"},
                {"text": "The database of Ledger API is PostgreSQL 16 (Multi-AZ) in production on 2026-06-10, reported by admin"},
            ],
            "What DB does Ledger API use?",
            "Ledger API",
            "database",
            "production",
            None,
            "PostgreSQL 16 (Multi-AZ)",
            None,
        ),
        (
            "NL8",
            "Raw NL Dependency Cascade from text",
            [
                {"text": "Gateway Host uses Python 3.10 in production on 2026-01-15, reported by devops"},
                {"text": "Token Worker uses FastAPI 0.115 in production on 2026-02-01; depends on Gateway Host"},
                {"text": "Gateway Host migrated to Python 3.12 in production on 2026-09-01, reported by devops"},
            ],
            "Gateway Host python version",
            "Gateway Host",
            "python_version",
            "production",
            None,
            "3.12",
            {"Token Worker"},
        ),
        (
            "NL9",
            "Raw NL Late-arriving stale claim rejected",
            [
                {"text": "Search Node uses OpenSearch 2 in production on 2026-08-01, reported by devops"},
                {"text": "Search Node uses Elasticsearch 7 in production on 2026-03-01, reported by user"},
            ],
            "Search Node",
            "Search Node",
            "technology",
            "production",
            None,
            "OpenSearch 2",
            None,
        ),
        (
            "NL10",
            "Raw NL Paraphrase Reinforce + Replace",
            [
                {"text": "Payment API uses PostgreSQL 16 in production on 2026-01-10, reported by user"},
                {"text": "Payment API uses Postgres 16 in production on 2026-02-10, reported by devops"},
                {"text": "Payment API uses PostgreSQL 16 as of 2026-04-01 in production"},
            ],
            "Payment API postgres",
            "Payment API",
            "postgres_version",
            "production",
            None,
            "16",
            None,
        ),
    ]
    for cid, desc, evs, q, qs, qa, qctx, qdate, exp, exp_stale in nl_cases:
        cases.append(
            EvalCase(
                case_id=cid,
                category="End-to-End Raw English",
                description=desc,
                events=evs,
                query=q,
                query_subject=qs,
                query_attribute=qa,
                query_context=qctx,
                query_date=qdate,
                expected_value=exp,
                expected_stale_subjects=exp_stale,
                raw_text_mode=True,
            )
        )

    # 41-50: Adversarial Multi-Hop Cascades & Paraphrase Corroboration
    adv_cases = [
        (
            "A1",
            "3-Hop Transitive Cascade (Infra -> Auth -> Agent)",
            [
                {"subject": "Cluster", "attribute": "version", "value": "1.29", "context": "production", "source": "devops", "date": "2026-01-10"},
                {"subject": "Auth", "attribute": "framework", "value": "FastAPI", "context": "production", "source": "devops", "date": "2026-02-01", "depends_on": ["Cluster"]},
                {"subject": "Agent", "attribute": "model", "value": "Graph v2", "context": "production", "source": "official", "date": "2026-02-15", "depends_on": ["Auth"]},
                {"subject": "Cluster", "attribute": "version", "value": "1.31", "context": "production", "source": "devops", "date": "2026-09-01"},
            ],
            "Cluster version",
            "Cluster",
            "version",
            "production",
            None,
            "1.31",
            {"Auth", "Agent"},
        ),
        (
            "A2",
            "4-Hop Cascade + Late Rumor Rejection",
            [
                {"subject": "VPC", "attribute": "cidr", "value": "10.0.0.0/16", "context": "production", "source": "admin", "date": "2026-01-05"},
                {"subject": "DB", "attribute": "database", "value": "PostgreSQL 16", "context": "production", "source": "admin", "date": "2026-01-15", "depends_on": ["VPC"]},
                {"subject": "Billing", "attribute": "sdk", "value": "SDK 2", "context": "production", "source": "devops", "date": "2026-01-25", "depends_on": ["DB"]},
                {"subject": "Compliance", "attribute": "sla", "value": "SOC2", "context": "production", "source": "admin", "date": "2026-02-01", "depends_on": ["Billing"]},
                {"subject": "VPC", "attribute": "cidr", "value": "10.99.0.0/16", "context": "production", "source": "rumor", "confidence": 0.25, "date": "2026-03-01"},
                {"subject": "VPC", "attribute": "cidr", "value": "10.20.0.0/16", "context": "production", "source": "admin", "date": "2026-08-01"},
            ],
            "VPC cidr",
            "VPC",
            "cidr",
            "production",
            None,
            "10.20.0.0/16",
            {"DB", "Billing", "Compliance"},
        ),
        (
            "A3",
            "Paraphrase Reinforce preserves truth over later rumor",
            [
                {"subject": "Store", "attribute": "database", "value": "PostgreSQL 16", "context": "production", "source": "user", "date": "2026-02-01"},
                {"subject": "Store", "attribute": "database", "value": "Postgres 16", "context": "production", "source": "devops", "date": "2026-02-15"},
                {"subject": "Store", "attribute": "database", "value": "SQLite", "context": "production", "source": "chat", "confidence": 0.65, "date": "2026-03-01"},
            ],
            "Store database",
            "Store",
            "database",
            "production",
            None,
            "PostgreSQL 16",
            None,
        ),
        (
            "A4",
            "3-Context Isolation (prod vs staging vs dev)",
            [
                {"subject": "Worker", "attribute": "cache", "value": "Redis 7 Cluster", "context": "production", "source": "devops", "date": "2026-02-01"},
                {"subject": "Worker", "attribute": "cache", "value": "Redis 7 Single", "context": "staging", "source": "devops", "date": "2026-03-01"},
                {"subject": "Worker", "attribute": "cache", "value": "InMemory", "context": "development", "source": "user", "date": "2026-04-01"},
            ],
            "Worker cache",
            "Worker",
            "cache",
            "staging",
            None,
            "Redis 7 Single",
            None,
        ),
        (
            "A5",
            "Time-Travel across 3 sequential replacements",
            [
                {"subject": "Model", "attribute": "version", "value": "v1.0", "context": "production", "source": "official", "date": "2026-01-01"},
                {"subject": "Model", "attribute": "version", "value": "v2.0", "context": "production", "source": "official", "date": "2026-04-01"},
                {"subject": "Model", "attribute": "version", "value": "v3.0", "context": "production", "source": "official", "date": "2026-08-01"},
            ],
            "Model version",
            "Model",
            "version",
            "production",
            "2026-05-15",
            "v2.0",
            None,
        ),
        (
            "A6",
            "Exact boundary date inclusiveness (valid_from == as_of)",
            [
                {"subject": "Deploy", "attribute": "tag", "value": "rel-1", "context": "production", "source": "ci", "date": "2026-01-01"},
                {"subject": "Deploy", "attribute": "tag", "value": "rel-2", "context": "production", "source": "ci", "date": "2026-06-01"},
            ],
            "Deploy tag",
            "Deploy",
            "tag",
            "production",
            "2026-06-01",
            "rel-2",
            None,
        ),
        (
            "A7",
            "Cascade NOT active prior to replacement date",
            [
                {"subject": "Base", "attribute": "os", "value": "Debian 12", "context": "production", "source": "devops", "date": "2026-01-10"},
                {"subject": "App", "attribute": "runtime", "value": "Python 3.11", "context": "production", "source": "devops", "date": "2026-02-01", "depends_on": ["Base"]},
                {"subject": "Base", "attribute": "os", "value": "Debian 13", "context": "production", "source": "devops", "date": "2026-09-01"},
            ],
            "Base os",
            "Base",
            "os",
            "production",
            "2026-05-01",
            "Debian 12",
            None,
        ),
        (
            "A8",
            "Global fallback matched when context-specific missing",
            [
                {"subject": "Org", "attribute": "timezone", "value": "UTC", "context": "global", "source": "official", "date": "2026-01-01"},
                {"subject": "Org", "attribute": "timezone", "value": "IST", "context": "india_office", "source": "admin", "date": "2026-02-01"},
            ],
            "Org timezone",
            "Org",
            "timezone",
            "us_office",
            None,
            "UTC",
            None,
        ),
        (
            "A9",
            "Modify chain followed by stale_risk cascade",
            [
                {"subject": "Catalog", "attribute": "database", "value": "PostgreSQL 16", "context": "production", "source": "admin", "date": "2026-02-01"},
                {"subject": "Search", "attribute": "indexer", "value": "Debezium", "context": "production", "source": "devops", "date": "2026-03-01", "depends_on": ["Catalog"]},
                {"subject": "Catalog", "attribute": "database", "value": "PostgreSQL 16 (Partitioned)", "context": "production", "source": "admin", "date": "2026-07-01"},
            ],
            "Catalog database",
            "Catalog",
            "database",
            "production",
            None,
            "PostgreSQL 16 (Partitioned)",
            {"Search"},
        ),
        (
            "A10",
            "Out-of-order late arrival ignored between valid intervals",
            [
                {"subject": "Gateway", "attribute": "tls", "value": "TLS 1.3", "context": "production", "source": "admin", "date": "2026-06-01"},
                {"subject": "Gateway", "attribute": "tls", "value": "TLS 1.1", "context": "production", "source": "devops", "date": "2026-02-01"},
            ],
            "Gateway tls",
            "Gateway",
            "tls",
            "production",
            None,
            "TLS 1.3",
            None,
        ),
    ]
    for cid, desc, evs, q, qs, qa, qctx, qdate, exp, exp_stale in adv_cases:
        cases.append(
            EvalCase(
                case_id=cid,
                category="Adversarial & Multi-Hop",
                description=desc,
                events=evs,
                query=q,
                query_subject=qs,
                query_attribute=qa,
                query_context=qctx,
                query_date=qdate,
                expected_value=exp,
                expected_stale_subjects=exp_stale,
            )
        )

    assert len(cases) == 50, f"Expected 50 eval cases, got {len(cases)}"
    return cases


def evaluate_ood_conflict_pairs() -> dict[str, Any]:
    """Evaluate trained PyTorch MemoryConflictNet on 20 unseen hand-written OOD conflict pairs."""
    ood_pairs = [
        ({"value": "3.13", "context": "staging", "date": "2026-05-01", "confidence": 0.88, "source": "devops"}, {"value": "3.11", "context": "production", "date": "2026-01-10", "confidence": 0.90, "source": "devops"}, "COEXIST"),
        ({"value": "SQLite", "context": "local", "date": "2026-04-01", "confidence": 0.85, "source": "user"}, {"value": "PostgreSQL 16", "context": "production", "date": "2026-02-01", "confidence": 0.95, "source": "admin"}, "COEXIST"),
        ({"value": "eu-west-1", "context": "eu_gdpr", "date": "2026-06-01", "confidence": 0.92, "source": "official"}, {"value": "us-east-1", "context": "us_prod", "date": "2026-01-01", "confidence": 0.94, "source": "official"}, "COEXIST"),
        ({"value": "Neovim", "context": "personal", "date": "2026-03-01", "confidence": 0.82, "source": "user"}, {"value": "VS Code", "context": "work", "date": "2026-02-01", "confidence": 0.84, "source": "user"}, "COEXIST"),
        ({"value": "PostgreSQL 16", "context": "production", "date": "2026-03-10", "confidence": 0.91, "source": "monitoring"}, {"value": "PostgreSQL 16", "context": "production", "date": "2026-01-15", "confidence": 0.85, "source": "user"}, "REINFORCE"),
        ({"value": "OAuth2 JWT", "context": "production", "date": "2026-04-01", "confidence": 0.93, "source": "devops"}, {"value": "OAuth2 JWT", "context": "production", "date": "2026-02-10", "confidence": 0.88, "source": "docs"}, "REINFORCE"),
        ({"value": "Python 3.12", "context": "production", "date": "2026-05-01", "confidence": 0.94, "source": "ci"}, {"value": "Python 3.12", "context": "production", "date": "2026-03-01", "confidence": 0.87, "source": "user"}, "REINFORCE"),
        ({"value": "TLS 1.3", "context": "production", "date": "2026-06-01", "confidence": 0.95, "source": "admin"}, {"value": "TLS 1.3", "context": "production", "date": "2026-02-01", "confidence": 0.92, "source": "monitoring"}, "REINFORCE"),
        ({"value": "Envoy 1.31", "context": "production", "date": "2026-09-01", "confidence": 0.93, "source": "devops"}, {"value": "Nginx 1.24", "context": "production", "date": "2026-01-10", "confidence": 0.90, "source": "devops"}, "REPLACE"),
        ({"value": "Kafka 3.8", "context": "production", "date": "2026-08-15", "confidence": 0.92, "source": "devops"}, {"value": "RabbitMQ 3.11", "context": "production", "date": "2026-02-01", "confidence": 0.89, "source": "devops"}, "REPLACE"),
        ({"value": "Staff Engineer", "context": "work", "date": "2026-10-01", "confidence": 0.95, "source": "admin"}, {"value": "Senior Engineer", "context": "work", "date": "2026-01-15", "confidence": 0.91, "source": "admin"}, "REPLACE"),
        ({"value": "OpenSearch 2", "context": "production", "date": "2026-07-20", "confidence": 0.92, "source": "devops"}, {"value": "Elasticsearch 7", "context": "production", "date": "2026-01-20", "confidence": 0.88, "source": "user"}, "REPLACE"),
        ({"value": "FastAPI 0.115 (Rate-Limited)", "context": "production", "date": "2026-06-15", "confidence": 0.94, "source": "admin"}, {"value": "FastAPI 0.115", "context": "production", "date": "2026-03-01", "confidence": 0.90, "source": "devops"}, "MODIFY"),
        ({"value": "Redis 7 (Sentinel HA)", "context": "production", "date": "2026-07-01", "confidence": 0.95, "source": "admin"}, {"value": "Redis 7", "context": "production", "date": "2026-04-01", "confidence": 0.91, "source": "devops"}, "MODIFY"),
        ({"value": "Daily Backup (Cross-Region S3)", "context": "production", "date": "2026-08-01", "confidence": 0.96, "source": "admin"}, {"value": "Daily Backup", "context": "production", "date": "2026-02-01", "confidence": 0.92, "source": "admin"}, "MODIFY"),
        ({"value": "OAuth2 with PKCE + mTLS", "context": "production", "date": "2026-09-10", "confidence": 0.95, "source": "admin"}, {"value": "OAuth2 with PKCE", "context": "production", "date": "2026-05-01", "confidence": 0.93, "source": "admin"}, "MODIFY"),
        ({"value": "Python 2.7", "context": "production", "date": "2026-07-01", "confidence": 0.25, "source": "rumor"}, {"value": "Python 3.12", "context": "production", "date": "2026-05-01", "confidence": 0.95, "source": "admin"}, "REJECT"),
        ({"value": "TLS 1.0", "context": "production", "date": "2026-08-01", "confidence": 0.30, "source": "unverified"}, {"value": "TLS 1.3", "context": "production", "date": "2026-04-01", "confidence": 0.96, "source": "admin"}, "REJECT"),
        ({"value": "MySQL 5.5", "context": "production", "date": "2026-01-10", "confidence": 0.85, "source": "user"}, {"value": "PostgreSQL 16", "context": "production", "date": "2026-06-01", "confidence": 0.95, "source": "admin"}, "REJECT"),
        ({"value": "Disabled", "context": "production", "date": "2026-02-01", "confidence": 0.72, "source": "chat"}, {"value": "Hourly Snapshot", "context": "production", "date": "2026-07-15", "confidence": 0.95, "source": "admin"}, "REJECT"),
    ]

    resolver = TorchConflictResolver()
    y_true = [lbl for _, _, lbl in ood_pairs]
    y_pred = [resolver.predict(inc, ex)["action"] for inc, ex, _ in ood_pairs]
    return {
        "model": resolver.metadata.get("model_name", "MemoryConflictNet"),
        "total_pairs": len(ood_pairs),
        "correct": sum(1 for a, b in zip(y_true, y_pred) if a == b),
        "accuracy": round(float(accuracy_score(y_true, y_pred)) * 100, 1),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 4),
    }


def run_evaluation() -> dict[str, Any]:
    cases = build_50_cases()
    nl_extractor = TorchNLExtractor()
    category_stats: dict[str, dict[str, int]] = {}
    details: list[dict[str, Any]] = []

    naive_total_pass = 0
    tfidf_total_pass = 0
    mesh_total_pass = 0

    for case in cases:
        cat = category_stats.setdefault(case.category, {"total": 0, "naive_pass": 0, "tfidf_pass": 0, "mesh_pass": 0})
        cat["total"] += 1

        naive = NaiveStoreRetrieveBaseline()
        tfidf = TfidfRagBaseline()
        mesh = MemoryMesh()

        for ev in case.events:
            if case.raw_text_mode:
                parsed, _ = nl_extractor.parse(ev["text"])
                ev_dict = {
                    "subject": parsed.subject,
                    "attribute": parsed.attribute,
                    "value": parsed.value,
                    "context": parsed.context,
                    "source": parsed.source,
                    "date": parsed.date,
                    "depends_on": parsed.depends_on,
                }
            else:
                ev_dict = ev

            naive.add(ev_dict)
            tfidf.add(ev_dict)
            mesh.add(
                subject=ev_dict["subject"],
                attribute=ev_dict["attribute"],
                value=ev_dict["value"],
                source=ev_dict.get("source", "user"),
                context=ev_dict.get("context", "global"),
                confidence=ev_dict.get("confidence"),
                valid_from=ev_dict["date"],
                depends_on=ev_dict.get("depends_on", []),
            )

        naive_res = naive.query(case.query, context=case.query_context, as_of=case.query_date)
        tfidf_res = tfidf.query(case.query, context=case.query_context, as_of=case.query_date)

        naive_ok = naive_res["value"] == case.expected_value
        tfidf_ok = tfidf_res["value"] == case.expected_value
        if case.expected_stale_subjects is not None:
            naive_ok = naive_ok and case.expected_stale_subjects.issubset(naive_res["stale_risk_subjects"])
            tfidf_ok = tfidf_ok and case.expected_stale_subjects.issubset(tfidf_res["stale_risk_subjects"])

        if case.query_date is not None:
            mems = mesh.as_of(case.query_date, subject=case.query_subject, context=case.query_context)
            mesh_val = mems[0].value if mems else None
        else:
            hits = mesh.retrieve(case.query, context=case.query_context, limit=1)
            mesh_val = hits[0]["memory"]["value"] if hits else None

        mesh_ok = mesh_val == case.expected_value
        if case.expected_stale_subjects is not None:
            stale_subjs = {m.subject for m in mesh.memories.values() if m.status == "current" and m.stale_risk}
            mesh_ok = mesh_ok and case.expected_stale_subjects.issubset(stale_subjs)

        if naive_ok:
            naive_total_pass += 1
            cat["naive_pass"] += 1
        if tfidf_ok:
            tfidf_total_pass += 1
            cat["tfidf_pass"] += 1
        if mesh_ok:
            mesh_total_pass += 1
            cat["mesh_pass"] += 1

        details.append(
            {
                "id": case.case_id,
                "category": case.category,
                "description": case.description,
                "expected": case.expected_value,
                "naive_val": naive_res["value"],
                "naive_pass": naive_ok,
                "tfidf_val": tfidf_res["value"],
                "tfidf_pass": tfidf_ok,
                "mesh_val": mesh_val,
                "mesh_pass": mesh_ok,
            }
        )

    ood_ml = evaluate_ood_conflict_pairs()

    return {
        "total_cases": len(cases),
        "naive_pass": naive_total_pass,
        "naive_accuracy": round(naive_total_pass / len(cases) * 100, 1),
        "tfidf_rag_pass": tfidf_total_pass,
        "tfidf_rag_accuracy": round(tfidf_total_pass / len(cases) * 100, 1),
        "mesh_pass": mesh_total_pass,
        "mesh_accuracy": round(mesh_total_pass / len(cases) * 100, 1),
        "ood_ml_evaluation": ood_ml,
        "categories": category_stats,
        "details": details,
    }


def format_markdown_table(report: dict[str, Any]) -> str:
    lines = [
        "| Category | Cases | Naive Keyword | TF-IDF Cosine RAG | MemoryMesh |",
        "|---|---:|---:|---:|---:|",
    ]
    for cat, st in report["categories"].items():
        n_acc = st["naive_pass"] / st["total"] * 100
        t_acc = st["tfidf_pass"] / st["total"] * 100
        m_acc = st["mesh_pass"] / st["total"] * 100
        lines.append(
            f"| {cat} | {st['total']} | {st['naive_pass']}/{st['total']} ({n_acc:.1f}%) | "
            f"{st['tfidf_pass']}/{st['total']} ({t_acc:.1f}%) | {st['mesh_pass']}/{st['total']} ({m_acc:.1f}%) |"
        )
    lines.append(
        f"| **Overall Total** | **{report['total_cases']}** | "
        f"**{report['naive_pass']}/{report['total_cases']} ({report['naive_accuracy']:.1f}%)** | "
        f"**{report['tfidf_rag_pass']}/{report['total_cases']} ({report['tfidf_rag_accuracy']:.1f}%)** | "
        f"**{report['mesh_pass']}/{report['total_cases']} ({report['mesh_accuracy']:.1f}%)** |"
    )
    return "\n".join(lines)


if __name__ == "__main__":
    summary = run_evaluation()
    table_md = format_markdown_table(summary)
    print("\n=== MemoryMesh 50-Case Conflict Evaluation ===\n")
    print(table_md)
    print("\nOOD PyTorch ConflictNet:", summary["ood_ml_evaluation"])

    out_json = Path(__file__).resolve().parent / "results.json"
    out_md = Path(__file__).resolve().parent / "results.md"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    out_md.write_text(
        "# MemoryMesh 50-Case Evaluation Results\n\n"
        + table_md
        + f"\n\n## Out-of-Distribution PyTorch Evaluation\n- {summary['ood_ml_evaluation']}\n",
        encoding="utf-8",
    )
    print(f"\nSaved results to {out_md} and {out_json}")
