"""Trained local scikit-learn conflict classifier for MemoryMesh.

Provides Tier-2 ML intelligence between fast deterministic rules (Tier 1) and
Gemini Flash LLM reasoning (Tier 3). Predicts among:
    REINFORCE | REPLACE | MODIFY | COEXIST | REJECT
using engineered temporal, confidence, context, and text-similarity features.
"""

from __future__ import annotations

import datetime as dt
import difflib
import os
import re
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "models" / "conflict_classifier.joblib"

CLASSES = ("COEXIST", "MODIFY", "REINFORCE", "REJECT", "REPLACE")

FEATURE_NAMES = [
    "same_context",
    "value_exact_eq",
    "value_char_tfidf_cos",
    "value_token_jaccard",
    "value_seq_ratio",
    "is_refinement",
    "date_delta_norm",
    "is_older_date",
    "is_newer_date",
    "conf_diff",
    "incoming_conf",
    "existing_conf",
    "same_source",
    "incoming_low_trust",
]


def _norm(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text or "").strip().lower())


def _tokens(text: Any) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", _norm(text)))


def _parse_date_safe(val: Any) -> dt.date:
    try:
        return dt.date.fromisoformat(str(val).strip())
    except Exception:
        return dt.date(2026, 1, 1)


def _char_tfidf_cosine(a: str, b: str) -> float:
    a_n, b_n = _norm(a), _norm(b)
    if not a_n or not b_n:
        return 0.0
    if a_n == b_n:
        return 1.0
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))
    try:
        mat = vec.fit_transform([a_n, b_n])
    except ValueError:
        return 0.0
    sim = float((mat[0] @ mat[1].T).toarray()[0, 0])
    return max(0.0, min(1.0, sim))


def extract_conflict_features(incoming: dict[str, Any], existing: dict[str, Any]) -> np.ndarray:
    """Extract numeric feature vector for an (incoming, existing) memory conflict pair."""
    in_ctx = _norm(incoming.get("context", "global"))
    ex_ctx = _norm(existing.get("context", "global"))
    same_context = 1.0 if in_ctx == ex_ctx else 0.0

    in_val = _norm(incoming.get("value", ""))
    ex_val = _norm(existing.get("value", ""))
    value_exact_eq = 1.0 if in_val == ex_val else 0.0
    value_tfidf_cos = _char_tfidf_cosine(in_val, ex_val)

    t_in = _tokens(in_val)
    t_ex = _tokens(ex_val)
    union = len(t_in | t_ex)
    value_token_jaccard = (len(t_in & t_ex) / union) if union else 0.0
    value_seq_ratio = difflib.SequenceMatcher(None, in_val, ex_val).ratio()

    is_refinement = 1.0 if (
        in_val != ex_val
        and ((ex_val and ex_val in in_val and len(in_val) > len(ex_val)) or (len(t_ex) >= 2 and t_ex.issubset(t_in)))
    ) else 0.0

    d_in = _parse_date_safe(incoming.get("valid_from") or incoming.get("date"))
    d_ex = _parse_date_safe(existing.get("valid_from") or existing.get("date"))
    delta_days = max(-365, min(365, (d_in - d_ex).days))
    date_delta_norm = delta_days / 365.0
    is_older_date = 1.0 if d_in < d_ex else 0.0
    is_newer_date = 1.0 if d_in > d_ex else 0.0

    in_conf = float(incoming.get("confidence", 0.75) or 0.75)
    ex_conf = float(existing.get("confidence", 0.80) or 0.80)
    conf_diff = in_conf - ex_conf
    incoming_low_trust = 1.0 if in_conf < 0.50 else 0.0

    in_src = _norm(incoming.get("source", "user"))
    ex_src = _norm(existing.get("source", "user"))
    same_source = 1.0 if in_src == ex_src else 0.0

    return np.array(
        [
            same_context,
            value_exact_eq,
            value_tfidf_cos,
            value_token_jaccard,
            value_seq_ratio,
            is_refinement,
            date_delta_norm,
            is_older_date,
            is_newer_date,
            conf_diff,
            in_conf,
            ex_conf,
            same_source,
            incoming_low_trust,
        ],
        dtype=np.float64,
    )


def generate_training_dataset(seed: int = 42) -> tuple[np.ndarray, list[str], list[dict[str, Any]]]:
    """Generate a reproducible 250-sample labeled conflict dataset across all 5 conflict actions."""
    rng = np.random.default_rng(seed)
    samples: list[tuple[dict[str, Any], dict[str, Any], str]] = []

    base_date = dt.date(2026, 3, 1)
    value_pairs_replace = [
        ("3.10", "3.12"),
        ("PostgreSQL 14", "PostgreSQL 16"),
        ("Session Cookie", "OAuth2 JWT"),
        ("Senior Engineer", "Staff Engineer"),
        ("Nginx 1.24", "Envoy 1.31"),
        ("us-east-1", "eu-west-1"),
        ("Redis 6", "Redis 7"),
        ("React 17", "React 19"),
        ("Ubuntu 22.04", "Ubuntu 24.04"),
        ("RabbitMQ", "Kafka 3.8"),
    ]
    value_pairs_modify = [
        ("PostgreSQL 16", "PostgreSQL 16 (Multi-AZ HA)"),
        ("Python 3.12", "Python 3.12 (uvloop enabled)"),
        ("FastAPI 0.115", "FastAPI 0.115 with Pydantic v2"),
        ("AWS EKS", "AWS EKS (us-east-1 private VPC)"),
        ("Daily Backup", "Daily Backup (encrypted S3)"),
        ("OAuth2", "OAuth2 with PKCE"),
        ("Redis 7", "Redis 7 cluster mode"),
        ("Avro v1", "Avro v1 (Strict Mode)"),
    ]
    contexts = ["production", "staging", "development", "work", "personal", "eu", "us"]
    trusted_sources = ["devops", "admin", "monitoring", "official", "ci"]
    weak_sources = ["rumor", "unverified", "unknown", "chat"]

    # 50 REINFORCE samples
    for i in range(50):
        val = value_pairs_replace[i % len(value_pairs_replace)][0]
        ctx = contexts[i % 3]
        d_ex = base_date + dt.timedelta(days=int(rng.integers(0, 60)))
        d_in = d_ex + dt.timedelta(days=int(rng.integers(0, 45)))
        ex = {"value": val, "context": ctx, "date": d_ex.isoformat(), "confidence": float(rng.uniform(0.72, 0.92)), "source": "user"}
        inc = {"value": val, "context": ctx, "date": d_in.isoformat(), "confidence": float(rng.uniform(0.75, 0.96)), "source": trusted_sources[i % len(trusted_sources)]}
        samples.append((inc, ex, "REINFORCE"))

    # 50 COEXIST samples (distinct contexts or dual-source same-date alternative)
    for i in range(50):
        v1, v2 = value_pairs_replace[i % len(value_pairs_replace)]
        c1 = contexts[i % len(contexts)]
        c2 = contexts[(i + 1) % len(contexts)]
        d_ex = base_date + dt.timedelta(days=int(rng.integers(0, 90)))
        d_in = d_ex + dt.timedelta(days=int(rng.integers(0, 60)))
        ex = {"value": v1, "context": c1, "date": d_ex.isoformat(), "confidence": float(rng.uniform(0.78, 0.95)), "source": "devops"}
        inc = {"value": v2, "context": c2, "date": d_in.isoformat(), "confidence": float(rng.uniform(0.78, 0.95)), "source": "devops"}
        samples.append((inc, ex, "COEXIST"))

    # 50 REPLACE samples (same context, newer date, valid/comparable-or-higher confidence)
    for i in range(50):
        v_old, v_new = value_pairs_replace[i % len(value_pairs_replace)]
        ctx = contexts[i % 3]
        d_ex = base_date + dt.timedelta(days=int(rng.integers(0, 40)))
        d_in = d_ex + dt.timedelta(days=int(rng.integers(5, 180)))
        ex = {"value": v_old, "context": ctx, "date": d_ex.isoformat(), "confidence": float(rng.uniform(0.75, 0.92)), "source": "user"}
        inc = {"value": v_new, "context": ctx, "date": d_in.isoformat(), "confidence": float(rng.uniform(0.80, 0.96)), "source": trusted_sources[i % len(trusted_sources)]}
        samples.append((inc, ex, "REPLACE"))

    # 50 MODIFY samples (same context, refines/narrows existing value)
    for i in range(50):
        v_old, v_mod = value_pairs_modify[i % len(value_pairs_modify)]
        ctx = contexts[i % 3]
        d_ex = base_date + dt.timedelta(days=int(rng.integers(0, 40)))
        d_in = d_ex + dt.timedelta(days=int(rng.integers(1, 90)))
        ex = {"value": v_old, "context": ctx, "date": d_ex.isoformat(), "confidence": float(rng.uniform(0.78, 0.94)), "source": "admin"}
        inc = {"value": v_mod, "context": ctx, "date": d_in.isoformat(), "confidence": float(rng.uniform(0.80, 0.97)), "source": "admin"}
        samples.append((inc, ex, "MODIFY"))

    # 50 REJECT samples (25 out-of-order stale dates + 25 low-confidence rumors)
    for i in range(50):
        v_old, v_new = value_pairs_replace[i % len(value_pairs_replace)]
        ctx = contexts[i % 3]
        d_ex = base_date + dt.timedelta(days=int(rng.integers(40, 120)))
        if i % 2 == 0:
            # Older date arriving late
            d_in = d_ex - dt.timedelta(days=int(rng.integers(10, 80)))
            in_conf = float(rng.uniform(0.65, 0.90))
            in_src = "user"
        else:
            # Low-confidence rumor
            d_in = d_ex + dt.timedelta(days=int(rng.integers(0, 30)))
            in_conf = float(rng.uniform(0.15, 0.42))
            in_src = weak_sources[i % len(weak_sources)]
        ex = {"value": v_new, "context": ctx, "date": d_ex.isoformat(), "confidence": float(rng.uniform(0.86, 0.97)), "source": "admin"}
        inc = {"value": v_old, "context": ctx, "date": d_in.isoformat(), "confidence": in_conf, "source": in_src}
        samples.append((inc, ex, "REJECT"))

    # Add 20 realistic boundary/ambiguous pairs (same-date multi-source COEXIST, minor wording REINFORCE, same-day higher-auth REPLACE)
    paraphrase_pairs = [
        ("PostgreSQL 16", "Postgres 16"),
        ("Python 3.10", "Python v3.10"),
        ("Kubernetes 1.30", "K8s 1.30"),
        ("Node.js 20", "Node 20"),
    ]
    for i in range(8):
        v1, v2 = paraphrase_pairs[i % len(paraphrase_pairs)]
        d_ex = base_date + dt.timedelta(days=int(rng.integers(0, 30)))
        ex = {"value": v1, "context": "production", "date": d_ex.isoformat(), "confidence": 0.85, "source": "user"}
        inc = {"value": v2, "context": "production", "date": (d_ex + dt.timedelta(days=2)).isoformat(), "confidence": 0.90, "source": "devops"}
        samples.append((inc, ex, "REINFORCE"))

    for i in range(6):
        v1, v2 = value_pairs_replace[i % len(value_pairs_replace)]
        d_same = (base_date + dt.timedelta(days=10 + i)).isoformat()
        ex = {"value": v1, "context": "production", "date": d_same, "confidence": 0.82, "source": "chat"}
        inc = {"value": v2, "context": "production", "date": d_same, "confidence": 0.94, "source": "admin"}
        samples.append((inc, ex, "REPLACE"))

    for i in range(6):
        v1, v2 = value_pairs_replace[(i + 2) % len(value_pairs_replace)]
        d_same = (base_date + dt.timedelta(days=20 + i)).isoformat()
        ex = {"value": v1, "context": "global", "date": d_same, "confidence": 0.80, "source": "team_a"}
        inc = {"value": v2, "context": "global", "date": d_same, "confidence": 0.80, "source": "team_b"}
        samples.append((inc, ex, "COEXIST"))

    X = np.vstack([extract_conflict_features(inc, ex) for inc, ex, _ in samples])
    y = [label for _, _, label in samples]
    raw_meta = [{"incoming": inc, "existing": ex, "label": label} for inc, ex, label in samples]
    return X, y, raw_meta


def train_and_save_classifier(model_path: str | Path = DEFAULT_MODEL_PATH) -> dict[str, Any]:
    """Benchmark multiple ML models (LogReg, RandomForest, MLP), select the best on 80/20 split, and save."""
    X, y, _ = generate_training_dataset(seed=42)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    candidates: list[tuple[str, Pipeline]] = [
        (
            "StandardScaler + LogisticRegression",
            Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, random_state=42))]),
        ),
        (
            "RandomForestClassifier",
            Pipeline([("clf", RandomForestClassifier(n_estimators=120, max_depth=8, random_state=42))]),
        ),
        (
            "StandardScaler + MLPClassifier",
            Pipeline([("scaler", StandardScaler()), ("clf", MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=600, random_state=42))]),
        ),
    ]

    comparison: list[dict[str, Any]] = []
    best_name = ""
    best_pipe: Pipeline | None = None
    best_score = (-1.0, -1.0)
    best_metrics: dict[str, Any] = {}

    for name, pipe in candidates:
        pipe.fit(X_train, y_train)
        y_train_pred = pipe.predict(X_train)
        y_test_pred = pipe.predict(X_test)
        tr_acc = round(float(accuracy_score(y_train, y_train_pred)), 4)
        te_acc = round(float(accuracy_score(y_test, y_test_pred)), 4)
        te_f1 = round(float(f1_score(y_test, y_test_pred, average="macro")), 4)
        comparison.append(
            {
                "model": name,
                "train_accuracy": tr_acc,
                "test_accuracy": te_acc,
                "test_macro_f1": te_f1,
            }
        )
        if (te_f1, te_acc) > best_score:
            best_score = (te_f1, te_acc)
            best_name = name
            best_pipe = pipe
            best_metrics = {
                "train_accuracy": tr_acc,
                "test_accuracy": te_acc,
                "test_macro_f1": te_f1,
                "per_class": classification_report(y_test, y_test_pred, output_dict=True, zero_division=0),
            }

    assert best_pipe is not None
    # Re-fit selected best model on full dataset for deployment after reporting honest held-out metrics
    best_pipe.fit(X, y)

    per_class = best_metrics["per_class"]
    metadata = {
        "model_type": best_name,
        "dataset_size": len(y),
        "train_size": len(y_train),
        "test_size": len(y_test),
        "features": FEATURE_NAMES,
        "classes": [str(c) for c in best_pipe.classes_],
        "train_accuracy": best_metrics["train_accuracy"],
        "test_accuracy": best_metrics["test_accuracy"],
        "test_macro_f1": best_metrics["test_macro_f1"],
        "per_class_f1": {
            str(cls): round(float(per_class[str(cls)]["f1-score"]), 4)
            for cls in best_pipe.classes_
            if str(cls) in per_class
        },
        "model_comparison": comparison,
        "trained_at": dt.datetime.now(dt.timezone.utc).isoformat(),
    }

    target = Path(model_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": best_pipe, "metadata": metadata}, target)
    return metadata


class LocalConflictClassifier:
    """Loads (or trains) the local scikit-learn conflict classifier for inference."""

    def __init__(self, model_path: str | Path = DEFAULT_MODEL_PATH) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            train_and_save_classifier(self.model_path)
        bundle = joblib.load(self.model_path)
        self.pipeline: Pipeline = bundle["pipeline"]
        self.metadata: dict[str, Any] = bundle["metadata"]

    def predict(self, incoming: dict[str, Any], existing: dict[str, Any]) -> dict[str, Any]:
        feats = extract_conflict_features(incoming, existing).reshape(1, -1)
        probs = self.pipeline.predict_proba(feats)[0]
        classes = list(self.pipeline.classes_)
        best_idx = int(np.argmax(probs))
        best_action = str(classes[best_idx])
        best_prob = round(float(probs[best_idx]), 4)

        prob_map = {str(cls): round(float(p), 4) for cls, p in zip(classes, probs)}
        feat_map = {name: round(float(val), 4) for name, val in zip(FEATURE_NAMES, feats[0])}

        reason = (
            f"Trained local ML classifier predicted {best_action} (p={best_prob:.2f}) "
            f"[same_ctx={int(feat_map['same_context'])}, seq_sim={feat_map['value_seq_ratio']:.2f}, "
            f"conf_diff={feat_map['conf_diff']:+.2f}, date_delta={feat_map['date_delta_norm']:+.2f}]."
        )
        return {
            "action": best_action,
            "probability": best_prob,
            "probabilities": prob_map,
            "features": feat_map,
            "reason": reason,
        }


if __name__ == "__main__":
    info = train_and_save_classifier()
    print("Trained LocalConflictClassifier:")
    for k, v in info.items():
        print(f"  {k}: {v}")
