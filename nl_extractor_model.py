"""Self-trained local NLP attribute & context extraction models for MemoryMesh.

Trains two TF-IDF + LogisticRegression classifiers:
1. Canonical `attribute` classifier (e.g., python_version, database, role, region, cache)
2. Scope `context` classifier (production, staging, development, work, personal, global)

Combines span extraction (`extract_with_rules`) with trained ML predictions so
plain-English inputs parse accurately with zero external LLM API calls.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Any

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline

from llm_parser import DEFAULT_CONTEXT, DEFAULT_SOURCE, ParsedMemory, extract_with_rules

DEFAULT_NL_MODEL_PATH = Path(__file__).resolve().parent / "models" / "nl_extractor.joblib"

_GENERIC_RULE_ATTRIBUTES = {"technology", "runtime", "fact", "status", "note", "platform"}


def build_nl_training_corpus() -> list[tuple[str, str, str]]:
    """Return labeled (sentence, canonical_attribute, context) training examples."""
    raw_by_attr: dict[str, list[tuple[str, str]]] = {
        "python_version": [
            ("Server A uses Python 3.10 in production", "production"),
            ("Server A migrated to Python 3.12 on prod", "production"),
            ("Worker B switched over to Python 3.11 in staging", "staging"),
            ("ML Service upgraded onto Python 3.12 for dev", "development"),
            ("Analytics runner uses py 3.11 in production", "production"),
            ("Inference API runs on Python 3.12 in staging", "staging"),
            ("Data pipeline upgraded to 3.12 Python runtime", "global"),
            ("CLI tool targets Python 3.10 on personal laptop", "personal"),
            ("Auth worker runs Python v3.11 at work", "work"),
            ("Backend service switched to Python 3.13 in staging", "staging"),
            ("Core API is running Python 3.12 on prod servers", "production"),
            ("Test runner uses Python 3.10 in development", "development"),
        ],
        "database": [
            ("Payment Gateway uses PostgreSQL 16 in production", "production"),
            ("Billing API switched to Postgres 15 on prod", "production"),
            ("Orders service stores data in MySQL 8 in staging", "staging"),
            ("Local sandbox runs SQLite 3 in development", "development"),
            ("User DB migrated to PostgreSQL 16 Multi-AZ in production", "production"),
            ("Catalog service moved onto MongoDB 7 in staging", "staging"),
            ("Reporting warehouse backed by CockroachDB in prod", "production"),
            ("Prototype app persists to SQLite on personal machine", "personal"),
            ("CRM service uses Postgres 16 at work", "work"),
            ("Ledger DB upgraded to PostgreSQL 16 in production", "production"),
            ("Inventory service switched from MySQL to Postgres 16", "global"),
            ("Dev environment uses local SQLite database", "development"),
        ],
        "framework": [
            ("Auth Service uses FastAPI 0.115 in production", "production"),
            ("Web portal built with React 18 in staging", "staging"),
            ("Admin UI migrated to Next.js 15 in prod", "production"),
            ("Internal API runs Django 5 in work cluster", "work"),
            ("Hobby site runs Flask 3 on personal server", "personal"),
            ("Gateway service upgraded to FastAPI 0.115 in dev", "development"),
            ("Dashboard frontend uses Vite and React 19", "global"),
            ("Microservice B switched to Express 5 in staging", "staging"),
            ("Notifications API runs FastAPI in production", "production"),
            ("Search frontend uses React 18 in production", "production"),
            ("Experiment app built with Django in dev", "development"),
            ("Side project uses FastAPI on personal host", "personal"),
        ],
        "cache": [
            ("Session store uses Redis 7 in production", "production"),
            ("Edge API caches with Memcached in staging", "staging"),
            ("Rate limiter switched to Redis 7 cluster on prod", "production"),
            ("Local cache uses in-memory Redis in development", "development"),
            ("Auth cache runs Redis 6 at work", "work"),
            ("Home lab uses Valkey cache for personal apps", "personal"),
            ("Token cache migrated from Memcached to Redis 7", "global"),
            ("Catalog cache uses Redis 7 in production", "production"),
            ("Search cache runs Memcached in staging", "staging"),
            ("Dev API skips Redis and uses local memory cache", "development"),
        ],
        "role": [
            ("Alice is Tech Lead at work", "work"),
            ("Bob got promoted to Staff Engineer at work", "work"),
            ("Priya serves as Security Architect in production ops", "production"),
            ("Maya works as ML Engineer at work", "work"),
            ("Liam became Engineering Manager at work", "work"),
            ("Nora is Principal Scientist in research", "work"),
            ("Alex is on-call lead for staging", "staging"),
            ("Sam is maintainer of personal open-source repo", "personal"),
            ("Jordan holds title of Staff AI Engineer", "global"),
            ("Riya switched roles to Platform Lead at work", "work"),
        ],
        "region": [
            ("Primary cluster deployed in us-east-1 in production", "production"),
            ("EU tenant runs in eu-central-1 in production", "production"),
            ("Staging stack hosted in us-west-2", "staging"),
            ("Dev preview deployed to eu-west-1 in development", "development"),
            ("Failover cluster moved to ap-south-1 in production", "production"),
            ("Personal blog hosted in us-east-2", "personal"),
            ("Corporate VPN gateway runs in eu-west-1 at work", "work"),
            ("Inference nodes deployed in us-central1", "global"),
            ("Canary cluster lives in us-west-2 in staging", "staging"),
            ("Backup replica located in eu-north-1 in prod", "production"),
        ],
        "cloud_provider": [
            ("Core platform runs on AWS in production", "production"),
            ("Training cluster hosted on GCP in development", "development"),
            ("Enterprise tenant runs on Azure at work", "work"),
            ("Edge workers deployed on Cloudflare in production", "production"),
            ("Staging previews hosted on Vercel in staging", "staging"),
            ("Side project runs on Fly.io for personal use", "personal"),
            ("Data lake migrated from AWS to GCP", "global"),
            ("Prod workloads run on AWS EKS", "production"),
            ("Staging cluster runs on GCP GKE", "staging"),
            ("Dev sandbox hosted on Azure", "development"),
        ],
        "sdk_version": [
            ("Billing Worker runs Python SDK 2.1 in production", "production"),
            ("Mobile app uses Stripe SDK 14 in staging", "staging"),
            ("Agent service upgraded to Google GenAI SDK 1.2 in dev", "development"),
            ("Checkout service uses Payments SDK 3.0 in production", "production"),
            ("Client app runs Analytics SDK 4.2 at work", "work"),
            ("Personal bot uses Discord SDK 2.4", "personal"),
            ("Telemetry worker switched to OpenTelemetry SDK 1.27", "global"),
            ("Auth client upgraded to OAuth SDK 5.1 in production", "production"),
            ("Test harness runs SDK 2.0 in staging", "staging"),
            ("Scraper service uses Client SDK 1.8 in dev", "development"),
        ],
        "preference": [
            ("User prefers dark mode for personal workspace", "personal"),
            ("Sanket prefers concise bullet summaries at work", "work"),
            ("Team prefers YAML config in staging", "staging"),
            ("Developer prefers VS Code in development", "development"),
            ("Alice prefers Vim keybindings for personal coding", "personal"),
            ("Ops team prefers Slack alerts in production", "production"),
            ("User prefers metric units", "global"),
            ("Engineer prefers Neovim on personal laptop", "personal"),
            ("Org prefers squash merges at work", "work"),
            ("On-call prefers PagerDuty escalation in prod", "production"),
        ],
        "port": [
            ("Redis Cache listens on port 6379 in production", "production"),
            ("FastAPI backend runs on port 8000 in development", "development"),
            ("Vite frontend serves on port 5173 in dev", "development"),
            ("Postgres primary accepts connections on port 5432 in prod", "production"),
            ("Staging gateway binds to port 8443 in staging", "staging"),
            ("Home media server listens on port 8096 for personal use", "personal"),
            ("Internal metrics exporter runs on port 9090 at work", "work"),
            ("Nginx proxy listens on port 443 in production", "production"),
            ("Staging worker health endpoint is port 8081", "staging"),
            ("SSH bastion listens on port 2222", "global"),
        ],
    }

    corpus: list[tuple[str, str, str]] = []
    for attr, entries in raw_by_attr.items():
        for sentence, ctx in entries:
            corpus.append((sentence, attr, ctx))

    # Add realistic paraphrased templates across diverse entity names so TF-IDF generalizes strongly
    entities = ["Gateway", "Order Service", "Inference Node", "Catalog API", "Edge Worker", "Admin Console"]
    ctx_phrases = [
        ("production", "in production"),
        ("production", "on prod"),
        ("staging", "in staging"),
        ("development", "in dev"),
        ("work", "at work"),
        ("personal", "for personal use"),
    ]
    template_specs: dict[str, list[tuple[str, list[str]]]] = {
        "python_version": [
            ("{e} switched to Python 3.12 {c}", ["3.12", "3.11"]),
            ("{e} upgraded runtime to Python 3.11 {c}", ["3.11"]),
            ("{e} uses py 3.10 {c}", ["3.10"]),
        ],
        "database": [
            ("{e} migrated to PostgreSQL 16 {c}", ["PostgreSQL 16"]),
            ("{e} stores records in MySQL 8 {c}", ["MySQL 8"]),
            ("{e} uses Postgres database {c}", ["Postgres"]),
        ],
        "framework": [
            ("{e} built with FastAPI 0.115 {c}", ["FastAPI"]),
            ("{e} frontend runs React 18 {c}", ["React 18"]),
            ("{e} backend uses Django 5 {c}", ["Django 5"]),
        ],
        "cache": [
            ("{e} caches sessions in Redis 7 {c}", ["Redis 7"]),
            ("{e} switched cache to Memcached {c}", ["Memcached"]),
        ],
        "role": [
            ("Dev {e} promoted to Staff Engineer {c}", ["Staff Engineer"]),
            ("Lead {e} serves as Tech Lead {c}", ["Tech Lead"]),
        ],
        "region": [
            ("{e} deployed in us-east-1 {c}", ["us-east-1"]),
            ("{e} cluster lives in eu-central-1 {c}", ["eu-central-1"]),
        ],
        "cloud_provider": [
            ("{e} hosted on AWS {c}", ["AWS"]),
            ("{e} workloads run on GCP {c}", ["GCP"]),
        ],
        "sdk_version": [
            ("{e} uses GenAI SDK 1.2 {c}", ["1.2"]),
            ("{e} upgraded to Stripe SDK 14 {c}", ["14"]),
        ],
        "preference": [
            ("Engineer {e} prefers dark mode {c}", ["dark mode"]),
            ("Team {e} prefers YAML config {c}", ["YAML"]),
        ],
        "port": [
            ("{e} listens on port 8080 {c}", ["8080"]),
            ("{e} server binds to port 5432 {c}", ["5432"]),
        ],
    }

    idx = 0
    for attr, tmpls in template_specs.items():
        for tmpl, _ in tmpls:
            for ent in entities[:4]:
                ctx, phrase = ctx_phrases[idx % len(ctx_phrases)]
                corpus.append((tmpl.format(e=ent, c=phrase), attr, ctx))
                idx += 1

    return corpus


def _make_text_pipeline() -> Pipeline:
    return Pipeline(
        [
            (
                "features",
                FeatureUnion(
                    [
                        ("word", TfidfVectorizer(ngram_range=(1, 2), lowercase=True)),
                        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), lowercase=True)),
                    ]
                ),
            ),
            ("clf", LogisticRegression(max_iter=1500, C=3.0, random_state=42)),
        ]
    )


def train_and_save_nl_extractor(model_path: str | Path = DEFAULT_NL_MODEL_PATH) -> dict[str, Any]:
    """Train attribute and context classifiers, report 80/20 metrics, and persist artifact."""
    corpus = build_nl_training_corpus()
    texts = [t for t, _, _ in corpus]
    attrs = [a for _, a, _ in corpus]
    ctxs = [c for _, _, c in corpus]

    X_train_a, X_test_a, y_train_a, y_test_a = train_test_split(
        texts, attrs, test_size=0.20, random_state=42, stratify=attrs
    )
    attr_pipe = _make_text_pipeline()
    attr_pipe.fit(X_train_a, y_train_a)
    pred_a = attr_pipe.predict(X_test_a)
    attr_acc = round(float(accuracy_score(y_test_a, pred_a)), 4)
    attr_f1 = round(float(f1_score(y_test_a, pred_a, average="macro")), 4)
    attr_pipe.fit(texts, attrs)

    X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(
        texts, ctxs, test_size=0.20, random_state=42, stratify=ctxs
    )
    ctx_pipe = _make_text_pipeline()
    ctx_pipe.fit(X_train_c, y_train_c)
    pred_c = ctx_pipe.predict(X_test_c)
    ctx_acc = round(float(accuracy_score(y_test_c, pred_c)), 4)
    ctx_f1 = round(float(f1_score(y_test_c, pred_c, average="macro")), 4)
    ctx_pipe.fit(texts, ctxs)

    metadata = {
        "model_type": "TF-IDF (word+char) + LogisticRegression (Attribute & Context)",
        "corpus_size": len(corpus),
        "attribute_classes": [str(c) for c in attr_pipe.named_steps["clf"].classes_],
        "context_classes": [str(c) for c in ctx_pipe.named_steps["clf"].classes_],
        "attribute_test_accuracy": attr_acc,
        "attribute_macro_f1": attr_f1,
        "context_test_accuracy": ctx_acc,
        "context_macro_f1": ctx_f1,
        "trained_at": dt.datetime.now(dt.timezone.utc).isoformat(),
    }

    target = Path(model_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"attr_pipe": attr_pipe, "ctx_pipe": ctx_pipe, "metadata": metadata}, target)
    return metadata


class LocalMemoryExtractor:
    """Self-trained NLP memory extractor (no external LLM calls)."""

    def __init__(self, model_path: str | Path = DEFAULT_NL_MODEL_PATH) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            train_and_save_nl_extractor(self.model_path)
        bundle = joblib.load(self.model_path)
        self.attr_pipe: Pipeline = bundle["attr_pipe"]
        self.ctx_pipe: Pipeline = bundle["ctx_pipe"]
        self.metadata: dict[str, Any] = bundle["metadata"]

    def predict_labels(self, text: str) -> dict[str, Any]:
        attr_probs = self.attr_pipe.predict_proba([text])[0]
        attr_classes = [str(c) for c in self.attr_pipe.named_steps["clf"].classes_]
        a_idx = int(attr_probs.argmax())

        ctx_probs = self.ctx_pipe.predict_proba([text])[0]
        ctx_classes = [str(c) for c in self.ctx_pipe.named_steps["clf"].classes_]
        c_idx = int(ctx_probs.argmax())

        return {
            "attribute": attr_classes[a_idx],
            "attribute_confidence": round(float(attr_probs[a_idx]), 4),
            "context": ctx_classes[c_idx],
            "context_confidence": round(float(ctx_probs[c_idx]), 4),
        }

    def parse(
        self,
        text: str,
        *,
        default_context: str = DEFAULT_CONTEXT,
        default_source: str = DEFAULT_SOURCE,
        reference_date: str | dt.date | None = None,
    ) -> tuple[ParsedMemory, dict[str, Any]]:
        """Extract structured memory fields using span rules + trained attribute/context classifiers."""
        base = extract_with_rules(
            text,
            default_context=default_context,
            default_source=default_source,
            reference_date=reference_date,
        )
        preds = self.predict_labels(text)

        final_attr = base.attribute
        if base.attribute in _GENERIC_RULE_ATTRIBUTES and preds["attribute_confidence"] >= 0.45:
            final_attr = preds["attribute"]

        final_ctx = base.context
        if (
            base.context == DEFAULT_CONTEXT
            and preds["context"] != "global"
            and preds["context_confidence"] >= 0.50
        ):
            final_ctx = preds["context"]

        refined = ParsedMemory(
            subject=base.subject,
            attribute=final_attr,
            value=base.value,
            context=final_ctx,
            source=base.source,
            date=base.date,
            depends_on=base.depends_on,
        )
        return refined, preds


if __name__ == "__main__":
    metrics = train_and_save_nl_extractor()
    print("Trained LocalMemoryExtractor:")
    for k, v in metrics.items():
        print(f"  {k}: {v}")
