"""30-case conflicting-fact evaluation: Naive Store-and-Retrieve Baseline vs MemoryMesh."""

from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from engine import MemoryMesh  # noqa: E402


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
        # Naive baseline ignores conflict resolution & valid_to intervals,
        # and returns the most recently appended keyword match.
        best: dict[str, Any] | None = None
        best_score = -1.0
        for idx, rec in enumerate(self.records):
            doc = f"{rec['subject']} {rec['attribute'].replace('_', ' ')} {rec['value']}"
            d_toks = _tokens(doc)
            overlap = len(q_toks & d_toks) / max(1, len(q_toks))
            if overlap == 0:
                continue
            # Slight recency-by-append-order tie-breaker (broken on out-of-order / rumor / context)
            score = overlap + idx * 0.001
            if score > best_score:
                best_score = score
                best = rec
        return {
            "value": best["value"] if best else None,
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


def build_30_cases() -> list[EvalCase]:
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
    for idx, (cid, subj, attr, v_old, v_new, d_old, d_new, q) in enumerate(replace_specs, start=1):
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

    assert len(cases) == 30, f"Expected 30 eval cases, got {len(cases)}"
    return cases


def run_evaluation() -> dict[str, Any]:
    cases = build_30_cases()
    category_stats: dict[str, dict[str, int]] = {}
    details: list[dict[str, Any]] = []

    naive_total_pass = 0
    mesh_total_pass = 0

    for case in cases:
        cat = category_stats.setdefault(case.category, {"total": 0, "naive_pass": 0, "mesh_pass": 0})
        cat["total"] += 1

        # Run Naive Baseline
        naive = NaiveStoreRetrieveBaseline()
        for ev in case.events:
            naive.add(ev)
        naive_res = naive.query(case.query, context=case.query_context, as_of=case.query_date)
        naive_ok = naive_res["value"] == case.expected_value
        if case.expected_stale_subjects is not None:
            naive_ok = naive_ok and case.expected_stale_subjects.issubset(naive_res["stale_risk_subjects"])

        # Run MemoryMesh
        mesh = MemoryMesh()
        for ev in case.events:
            mesh.add(
                subject=ev["subject"],
                attribute=ev["attribute"],
                value=ev["value"],
                source=ev.get("source", "user"),
                context=ev.get("context", "global"),
                confidence=ev.get("confidence"),
                valid_from=ev["date"],
                depends_on=ev.get("depends_on", []),
            )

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
                "mesh_val": mesh_val,
                "mesh_pass": mesh_ok,
            }
        )

    return {
        "total_cases": len(cases),
        "naive_pass": naive_total_pass,
        "naive_accuracy": round(naive_total_pass / len(cases) * 100, 1),
        "mesh_pass": mesh_total_pass,
        "mesh_accuracy": round(mesh_total_pass / len(cases) * 100, 1),
        "categories": category_stats,
        "details": details,
    }


def format_markdown_table(report: dict[str, Any]) -> str:
    lines = [
        "| Category | Cases | Naive Baseline | MemoryMesh |",
        "|---|---:|---:|---:|",
    ]
    for cat, st in report["categories"].items():
        n_acc = st["naive_pass"] / st["total"] * 100
        m_acc = st["mesh_pass"] / st["total"] * 100
        lines.append(
            f"| {cat} | {st['total']} | {st['naive_pass']}/{st['total']} ({n_acc:.1f}%) | {st['mesh_pass']}/{st['total']} ({m_acc:.1f}%) |"
        )
    lines.append(
        f"| **Overall Total** | **{report['total_cases']}** | **{report['naive_pass']}/{report['total_cases']} ({report['naive_accuracy']:.1f}%)** | **{report['mesh_pass']}/{report['total_cases']} ({report['mesh_accuracy']:.1f}%)** |"
    )
    return "\n".join(lines)


if __name__ == "__main__":
    summary = run_evaluation()
    table_md = format_markdown_table(summary)
    print("\n=== MemoryMesh 30-Case Conflict Evaluation ===\n")
    print(table_md)

    out_json = Path(__file__).resolve().parent / "results.json"
    out_md = Path(__file__).resolve().parent / "results.md"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    out_md.write_text(
        "# MemoryMesh 30-Case Evaluation Results\n\n" + table_md + "\n",
        encoding="utf-8",
    )
    print(f"\nSaved results to {out_md} and {out_json}")
