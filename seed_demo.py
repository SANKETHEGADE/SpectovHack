"""Deterministic 16-layer enterprise scripted scenarios for MemoryMesh.

Spans 42 events producing 41+ graph nodes across 16 architectural layers (L1..L16):
Cloud -> Network -> Compute -> Runtimes -> Storage -> Cache -> Messaging ->
Security -> Gateway -> Services -> Embeddings -> Agents -> RAG -> Telemetry ->
Org -> Governance.
Demonstrates ADD, REINFORCE, COEXIST, REJECT, MODIFY, REPLACE, and 16-layer cascades.
"""

from __future__ import annotations

from typing import Any

from engine import MemoryMesh

DEMO_SCENARIOS: list[dict[str, Any]] = [
    # L1: Cloud & Region
    {"scenario": "L1 Cloud: Primary Region", "input_text": "Cloud Region deployed in us-east-1 in production on 2026-01-02, reported by admin.", "subject": "Cloud Region", "attribute": "region", "value": "us-east-1", "context": "production", "source": "admin", "date": "2026-01-02", "confidence": 0.96, "depends_on": []},
    {"scenario": "L1 Cloud: Failover Region", "input_text": "Failover Region deployed in eu-central-1 in dr on 2026-01-03, reported by admin.", "subject": "Failover Region", "attribute": "region", "value": "eu-central-1", "context": "dr", "source": "admin", "date": "2026-01-03", "confidence": 0.94, "depends_on": ["Cloud Region"]},

    # L2: VPC & Edge DNS
    {"scenario": "L2 Network: VPC CIDR", "input_text": "VPC Network CIDR is 10.20.0.0/16 in production on 2026-01-05; depends on Cloud Region.", "subject": "VPC Network", "attribute": "cidr", "value": "10.20.0.0/16", "context": "production", "source": "admin", "date": "2026-01-05", "confidence": 0.95, "depends_on": ["Cloud Region"]},
    {"scenario": "L2 Network: Edge CDN", "input_text": "Edge CDN uses Cloudflare Workers in production on 2026-01-06; depends on VPC Network.", "subject": "Edge CDN", "attribute": "cdn", "value": "Cloudflare Workers", "context": "production", "source": "devops", "date": "2026-01-06", "confidence": 0.92, "depends_on": ["VPC Network"]},

    # L3: Compute & K8s
    {"scenario": "L3 Compute: Kubernetes Cluster", "input_text": "Kubernetes Cluster uses v1.29 in production on 2026-01-08; depends on VPC Network.", "subject": "Kubernetes Cluster", "attribute": "cluster_version", "value": "v1.29", "context": "production", "source": "devops", "date": "2026-01-08", "confidence": 0.92, "depends_on": ["VPC Network"]},
    {"scenario": "L3 Compute: GPU Inference Pool", "input_text": "GPU Inference Pool uses A100-80GB x8 in production on 2026-01-10; depends on Kubernetes Cluster.", "subject": "GPU Inference Pool", "attribute": "gpu", "value": "A100-80GB x8", "context": "production", "source": "devops", "date": "2026-01-10", "confidence": 0.93, "depends_on": ["Kubernetes Cluster"]},

    # L4: Language Runtimes
    {"scenario": "L4 Runtime: Server A Python", "input_text": "Server A uses Python 3.10 in production on 2026-01-15; depends on Kubernetes Cluster.", "subject": "Server A", "attribute": "python_version", "value": "3.10", "context": "production", "source": "devops", "date": "2026-01-15", "confidence": 0.90, "depends_on": ["Kubernetes Cluster"]},
    {"scenario": "L4 Runtime: Worker Node.js", "input_text": "Worker Runtime uses Node 20 LTS in production on 2026-01-16; depends on Kubernetes Cluster.", "subject": "Worker Runtime", "attribute": "node_version", "value": "Node 20 LTS", "context": "production", "source": "devops", "date": "2026-01-16", "confidence": 0.90, "depends_on": ["Kubernetes Cluster"]},

    # L5: Primary Databases
    {"scenario": "L5 Storage: Payment Gateway DB", "input_text": "Payment Gateway DB uses PostgreSQL 16 in production on 2026-01-20; depends on VPC Network.", "subject": "Payment Gateway DB", "attribute": "database", "value": "PostgreSQL 16", "context": "production", "source": "admin", "date": "2026-01-20", "confidence": 0.95, "depends_on": ["VPC Network"]},
    {"scenario": "L5 Storage: Vector Memory Store", "input_text": "Vector Memory Store uses SQLite Graph Index in production on 2026-01-22; depends on Server A.", "subject": "Vector Memory Store", "attribute": "storage", "value": "SQLite Graph Index", "context": "production", "source": "devops", "date": "2026-01-22", "confidence": 0.91, "depends_on": ["Server A"]},

    # L6: Caching & In-Memory
    {"scenario": "L6 Cache: Session Cache", "input_text": "Session Cache uses Redis 6 in production on 2026-01-25; depends on Server A.", "subject": "Session Cache", "attribute": "cache", "value": "Redis 6", "context": "production", "source": "devops", "date": "2026-01-25", "confidence": 0.90, "depends_on": ["Server A"]},
    {"scenario": "L6 Cache: Rate Limit Cache", "input_text": "Rate Limit Cache uses Memcached 1.6 in production on 2026-01-26; depends on VPC Network.", "subject": "Rate Limit Cache", "attribute": "cache", "value": "Memcached 1.6", "context": "production", "source": "devops", "date": "2026-01-26", "confidence": 0.89, "depends_on": ["VPC Network"]},

    # L7: Event Bus & Queues
    {"scenario": "L7 Messaging: Event Bus", "input_text": "Event Bus uses RabbitMQ 3.11 in production on 2026-01-28; depends on Kubernetes Cluster.", "subject": "Event Bus", "attribute": "broker", "value": "RabbitMQ 3.11", "context": "production", "source": "devops", "date": "2026-01-28", "confidence": 0.91, "depends_on": ["Kubernetes Cluster"]},
    {"scenario": "L7 Messaging: Dead Letter Queue", "input_text": "Dead Letter Queue uses SQS FIFO in production on 2026-01-29; depends on Event Bus.", "subject": "Dead Letter Queue", "attribute": "queue", "value": "SQS FIFO", "context": "production", "source": "devops", "date": "2026-01-29", "confidence": 0.90, "depends_on": ["Event Bus"]},

    # L8: Identity & Vault Security
    {"scenario": "L8 Security: Secrets Vault", "input_text": "Secrets Vault enforces TLS 1.3 in production on 2026-02-01; depends on Cloud Region.", "subject": "Secrets Vault", "attribute": "tls_version", "value": "TLS 1.3", "context": "production", "source": "admin", "date": "2026-02-01", "confidence": 0.96, "depends_on": ["Cloud Region"]},
    {"scenario": "L8 Security: KMS Key Policy", "input_text": "KMS Key Policy enforces AES-256-GCM 30d in production on 2026-02-02; depends on Secrets Vault.", "subject": "KMS Key Policy", "attribute": "encryption", "value": "AES-256-GCM 30d", "context": "production", "source": "admin", "date": "2026-02-02", "confidence": 0.95, "depends_on": ["Secrets Vault"]},

    # L9: API Gateway & Auth
    {"scenario": "L9 Gateway: Auth Service", "input_text": "Auth Service uses FastAPI 0.110 in production on 2026-02-05; depends on Server A, Session Cache, Secrets Vault.", "subject": "Auth Service", "attribute": "framework", "value": "FastAPI 0.110", "context": "production", "source": "devops", "date": "2026-02-05", "confidence": 0.91, "depends_on": ["Server A", "Session Cache", "Secrets Vault"]},
    {"scenario": "L9 Gateway: API Gateway", "input_text": "API Gateway uses Envoy 1.31 in production on 2026-02-06; depends on Edge CDN, Auth Service, Rate Limit Cache.", "subject": "API Gateway", "attribute": "proxy", "value": "Envoy 1.31", "context": "production", "source": "devops", "date": "2026-02-06", "confidence": 0.92, "depends_on": ["Edge CDN", "Auth Service", "Rate Limit Cache"]},

    # L10: Core Microservices
    {"scenario": "L10 Service: Billing Worker", "input_text": "Billing Worker runs Python SDK 2.1 in production on 2026-02-10; depends on Auth Service, Payment Gateway DB.", "subject": "Billing Worker", "attribute": "sdk_version", "value": "Python SDK 2.1", "context": "production", "source": "devops", "date": "2026-02-10", "confidence": 0.89, "depends_on": ["Auth Service", "Payment Gateway DB"]},
    {"scenario": "L10 Service: Order API", "input_text": "Order API uses OAuth2 JWT in production on 2026-02-12; depends on API Gateway, Event Bus.", "subject": "Order API", "attribute": "protocol", "value": "OAuth2 JWT", "context": "production", "source": "devops", "date": "2026-02-12", "confidence": 0.90, "depends_on": ["API Gateway", "Event Bus"]},
    {"scenario": "L10 Service: Notification Service", "input_text": "Notification Service uses gRPC v2 in production on 2026-02-14; depends on Dead Letter Queue, Worker Runtime.", "subject": "Notification Service", "attribute": "protocol", "value": "gRPC v2", "context": "production", "source": "devops", "date": "2026-02-14", "confidence": 0.90, "depends_on": ["Dead Letter Queue", "Worker Runtime"]},

    # L11: NLP & Embeddings
    {"scenario": "L11 Embedding: Tokenizer Service", "input_text": "Tokenizer Service uses Hashed Subword 8192 in production on 2026-02-15; depends on Server A.", "subject": "Tokenizer Service", "attribute": "tokenizer", "value": "Hashed Subword 8192", "context": "production", "source": "official", "date": "2026-02-15", "confidence": 0.93, "depends_on": ["Server A"]},
    {"scenario": "L11 Embedding: Embedding Pipeline", "input_text": "Embedding Pipeline uses MemoryNLNet 2.86M in production on 2026-02-16; depends on Tokenizer Service, GPU Inference Pool.", "subject": "Embedding Pipeline", "attribute": "pipeline", "value": "MemoryNLNet 2.86M", "context": "production", "source": "official", "date": "2026-02-16", "confidence": 0.93, "depends_on": ["Tokenizer Service", "GPU Inference Pool"]},

    # L12: AI Agents & Models
    {"scenario": "L12 Agent: Conflict Resolver Model", "input_text": "Conflict Resolver Model uses MemoryConflictNet 2.53M in production on 2026-02-17; depends on GPU Inference Pool, Vector Memory Store.", "subject": "Conflict Resolver Model", "attribute": "model", "value": "MemoryConflictNet 2.53M", "context": "production", "source": "official", "date": "2026-02-17", "confidence": 0.94, "depends_on": ["GPU Inference Pool", "Vector Memory Store"]},
    {"scenario": "L12 Agent: AI Agent Orchestrator", "input_text": "AI Agent Orchestrator uses MemoryMesh Graph v2 in production on 2026-02-18; depends on Order API, Embedding Pipeline, Conflict Resolver Model.", "subject": "AI Agent Orchestrator", "attribute": "model", "value": "MemoryMesh Graph v2", "context": "production", "source": "official", "date": "2026-02-18", "confidence": 0.93, "depends_on": ["Order API", "Embedding Pipeline", "Conflict Resolver Model"]},

    # L13: RAG & Grounding
    {"scenario": "L13 RAG: Context Builder", "input_text": "RAG Context Builder uses Context-Aware Ranker v2 in production on 2026-02-19; depends on AI Agent Orchestrator, Vector Memory Store.", "subject": "RAG Context Builder", "attribute": "ranker", "value": "Context-Aware Ranker v2", "context": "production", "source": "official", "date": "2026-02-19", "confidence": 0.93, "depends_on": ["AI Agent Orchestrator", "Vector Memory Store"]},
    {"scenario": "L13 RAG: Hallucination Guard", "input_text": "Hallucination Guard enforces Citation Strict Mode in production on 2026-02-20; depends on RAG Context Builder.", "subject": "Hallucination Guard", "attribute": "grounding", "value": "Citation Strict Mode", "context": "production", "source": "official", "date": "2026-02-20", "confidence": 0.95, "depends_on": ["RAG Context Builder"]},

    # L14: Observability & Audit
    {"scenario": "L14 Telemetry: Metrics Exporter", "input_text": "Metrics Exporter uses Prometheus 2.54 in production on 2026-02-21; depends on API Gateway, AI Agent Orchestrator.", "subject": "Metrics Exporter", "attribute": "metrics", "value": "Prometheus 2.54", "context": "production", "source": "devops", "date": "2026-02-21", "confidence": 0.91, "depends_on": ["API Gateway", "AI Agent Orchestrator"]},
    {"scenario": "L14 Telemetry: Conflict Audit Log", "input_text": "Conflict Audit Log uses SQLite WAL Append-Only in production on 2026-02-22; depends on Conflict Resolver Model.", "subject": "Conflict Audit Log", "attribute": "audit", "value": "SQLite WAL Append-Only", "context": "production", "source": "admin", "date": "2026-02-22", "confidence": 0.95, "depends_on": ["Conflict Resolver Model"]},

    # L15: Org & Ownership
    {"scenario": "L15 Org: Lead Engineer", "input_text": "Alice role is Senior Engineer at work on 2026-02-23.", "subject": "Alice", "attribute": "role", "value": "Senior Engineer", "context": "work", "source": "admin", "date": "2026-02-23", "confidence": 0.94, "depends_on": []},
    {"scenario": "L15 Org: Platform Team", "input_text": "Platform Team owns Core SRE Rotation at work on 2026-02-24; depends on Alice.", "subject": "Platform Team", "attribute": "team", "value": "Core SRE Rotation", "context": "work", "source": "admin", "date": "2026-02-24", "confidence": 0.92, "depends_on": ["Alice"]},
    {"scenario": "L15 Org: ML Ops Team", "input_text": "ML Ops Team owns AI Reliability Group at work on 2026-02-25; depends on Hallucination Guard.", "subject": "ML Ops Team", "attribute": "team", "value": "AI Reliability Group", "context": "work", "source": "admin", "date": "2026-02-25", "confidence": 0.92, "depends_on": ["Hallucination Guard"]},

    # L16: Policy, SLA & Compliance
    {"scenario": "L16 Policy: SOC2 Compliance", "input_text": "SOC2 Compliance Policy requires Encrypted Audit Trail in production on 2026-02-26; depends on KMS Key Policy, Payment Gateway DB, Conflict Audit Log.", "subject": "SOC2 Compliance", "attribute": "compliance", "value": "Encrypted Audit Trail", "context": "production", "source": "admin", "date": "2026-02-26", "confidence": 0.96, "depends_on": ["KMS Key Policy", "Payment Gateway DB", "Conflict Audit Log"]},
    {"scenario": "L16 Policy: On-Call Runbook", "input_text": "On-Call Runbook SLA is 15-min Escalation in production on 2026-03-01; depends on Metrics Exporter, Platform Team.", "subject": "On-Call Runbook", "attribute": "sla", "value": "15-min Escalation", "context": "production", "source": "official", "date": "2026-03-01", "confidence": 0.92, "depends_on": ["Metrics Exporter", "Platform Team"]},
    {"scenario": "L16 Policy: AI Safety Charter", "input_text": "AI Safety Charter mandates Human-Override Enabled in production on 2026-03-02; depends on Hallucination Guard, ML Ops Team.", "subject": "AI Safety Charter", "attribute": "policy", "value": "Human-Override Enabled", "context": "production", "source": "official", "date": "2026-03-02", "confidence": 0.96, "depends_on": ["Hallucination Guard", "ML Ops Team"]},

    # --- Conflict & Evolution Scenarios across the 16 layers ---
    {"scenario": "Reinforce (L4): Corroborate Server A", "input_text": "Monitoring confirms Server A uses Python 3.10 in production on 2026-03-10.", "subject": "Server A", "attribute": "python_version", "value": "3.10", "context": "production", "source": "monitoring", "date": "2026-03-10", "confidence": 0.93, "depends_on": []},
    {"scenario": "Coexist (L4): Staging Python 3.13", "input_text": "Server A uses Python 3.13 in staging on 2026-04-01, reported by devops.", "subject": "Server A", "attribute": "python_version", "value": "3.13", "context": "staging", "source": "devops", "date": "2026-04-01", "confidence": 0.88, "depends_on": []},
    {"scenario": "Coexist (L12): EU Compliance Agent", "input_text": "AI Agent Orchestrator uses MemoryMesh EU-Isolated in eu_prod on 2026-04-05, reported by official.", "subject": "AI Agent Orchestrator", "attribute": "model", "value": "MemoryMesh EU-Isolated", "context": "eu_prod", "source": "official", "date": "2026-04-05", "confidence": 0.92, "depends_on": []},
    {"scenario": "Reject (L4): Rumor Python 2.7", "input_text": "Rumor says Server A uses Python 2.7 in production on 2026-04-12.", "subject": "Server A", "attribute": "python_version", "value": "2.7", "context": "production", "source": "rumor", "date": "2026-04-12", "confidence": 0.30, "depends_on": []},
    {"scenario": "Reject (L8): Stale Vault Downgrade", "input_text": "Unverified report says Secrets Vault uses TLS 1.0 in production on 2026-04-20.", "subject": "Secrets Vault", "attribute": "tls_version", "value": "TLS 1.0", "context": "production", "source": "unverified", "date": "2026-04-20", "confidence": 0.25, "depends_on": []},
    {"scenario": "Modify (L5): Multi-AZ HA Refinement", "input_text": "Payment Gateway DB uses PostgreSQL 16 (Multi-AZ HA) in production on 2026-06-15, reported by admin.", "subject": "Payment Gateway DB", "attribute": "database", "value": "PostgreSQL 16 (Multi-AZ HA)", "context": "production", "source": "admin", "date": "2026-06-15", "confidence": 0.96, "depends_on": []},
    {"scenario": "Replace (L15): Alice Promotion", "input_text": "Alice's role changed to Staff Engineer at work on 2026-07-01, reported by admin.", "subject": "Alice", "attribute": "role", "value": "Staff Engineer", "context": "work", "source": "admin", "date": "2026-07-01", "confidence": 0.96, "depends_on": [], "use_nl_parser": True},
    {"scenario": "Ambiguous Same-Date Conflict (L10 -> PyTorch Net)", "input_text": "Notification Service uses GraphQL Subscriptions in production on 2026-02-14, reported by official.", "subject": "Notification Service", "attribute": "protocol", "value": "GraphQL Subscriptions", "context": "production", "source": "official", "date": "2026-02-14", "confidence": 0.90, "depends_on": ["Dead Letter Queue", "Worker Runtime"]},
    {"scenario": "Ambiguous Cache Switch (L6 -> PyTorch Net)", "input_text": "Rate Limit Cache switched to Redis 7 in production on 2026-01-26, reported by monitoring.", "subject": "Rate Limit Cache", "attribute": "cache", "value": "Redis 7", "context": "production", "source": "monitoring", "date": "2026-01-26", "confidence": 0.90, "depends_on": ["VPC Network"]},
    {"scenario": "Replace + 16-Layer Cascade (L4 -> L16)", "input_text": "Server A migrated to Python 3.12 in production on 2026-09-01, reported by devops.", "subject": "Server A", "attribute": "python_version", "value": "3.12", "context": "production", "source": "devops", "date": "2026-09-01", "confidence": 0.95, "depends_on": ["Kubernetes Cluster"], "use_nl_parser": True},
]


def seed_mesh(
    mesh: MemoryMesh | None = None,
    *,
    second_opinion_hook: Any | None = None,
    nl_parser_fn: Any | None = None,
) -> tuple[MemoryMesh, list[dict[str, Any]]]:
    """Load all deterministic 16-layer demo scenarios into a fresh or provided MemoryMesh."""
    target = mesh if mesh is not None else MemoryMesh()
    results: list[dict[str, Any]] = []

    for item in DEMO_SCENARIOS:
        subj = item["subject"]
        attr = item["attribute"]
        val = item["value"]
        ctx = item["context"]
        src = item["source"]
        eff_date = item["date"]
        deps = list(item["depends_on"])
        extractor = "seed_script"

        if item.get("use_nl_parser") and nl_parser_fn is not None:
            parsed_mem, _ = nl_parser_fn(
                item["input_text"],
                default_context=ctx,
                default_source=src,
                reference_date=eff_date,
            )
            subj = parsed_mem.subject or subj
            attr = parsed_mem.attribute or attr
            val = parsed_mem.value or val
            ctx = parsed_mem.context or ctx
            src = parsed_mem.source or src
            eff_date = parsed_mem.date or eff_date
            deps = parsed_mem.depends_on or deps
            extractor = "pytorch_nl_net"

        decision = target.add(
            subject=subj,
            attribute=attr,
            value=val,
            source=src,
            context=ctx,
            confidence=item["confidence"],
            valid_from=eff_date,
            depends_on=deps,
            second_opinion_hook=second_opinion_hook,
            input_text=item["input_text"],
            parsed={
                "subject": subj,
                "attribute": attr,
                "value": val,
                "context": ctx,
                "source": src,
                "date": eff_date,
                "depends_on": deps,
            },
            extractor=extractor,
        )
        out = decision.to_dict()
        out["scenario"] = item["scenario"]
        results.append(out)

    return target, results
