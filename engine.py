"""Core conflict-aware temporal memory engine for MemoryMesh (pure Python stdlib).

Implements:
- Memory dataclass with temporal validity, provenance history, confidence, context, and dependencies
- MemoryMesh.add() with ADD / REINFORCE / REPLACE / MODIFY / COEXIST / REJECT decisions
- Optional LLM second-opinion hook for ambiguous conflicts (with rule fallback)
- Transitive dependency cascade flagging (`stale_risk`)
- Time-travel retrieval via `as_of(date)`
- Context-aware ranked retrieval via `retrieve(query, context, date)`
- Graph export (`graph(as_of=...)`) for visualization
"""

from __future__ import annotations

import datetime as dt
import difflib
import re
from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Any, Callable

VALID_STATUSES = ("current", "historical", "rejected")
VALID_ACTIONS = ("ADD", "REINFORCE", "REPLACE", "MODIFY", "COEXIST", "REJECT")

GRAPH_LAYERS: tuple[dict[str, str], ...] = (
    {"id": "L1_cloud", "label": "L1 · Cloud & Region"},
    {"id": "L2_network", "label": "L2 · VPC & Edge DNS"},
    {"id": "L3_compute", "label": "L3 · Compute & K8s"},
    {"id": "L4_runtime", "label": "L4 · Language Runtimes"},
    {"id": "L5_storage", "label": "L5 · Primary Databases"},
    {"id": "L6_cache", "label": "L6 · Caching & In-Memory"},
    {"id": "L7_messaging", "label": "L7 · Event Bus & Queues"},
    {"id": "L8_security", "label": "L8 · Identity & Vault"},
    {"id": "L9_gateway", "label": "L9 · API Gateway & Auth"},
    {"id": "L10_service", "label": "L10 · Core Microservices"},
    {"id": "L11_embedding", "label": "L11 · NLP & Embeddings"},
    {"id": "L12_agent", "label": "L12 · AI Agents & Models"},
    {"id": "L13_rag", "label": "L13 · RAG & Grounding"},
    {"id": "L14_telemetry", "label": "L14 · Observability & Audit"},
    {"id": "L15_org", "label": "L15 · Org & Ownership"},
    {"id": "L16_policy", "label": "L16 · Policy, SLA & Compliance"},
)


def infer_memory_layer(subject: str, attribute: str) -> str:
    """Map a memory to one of the 16 architectural graph layers."""
    attr = _normalize_attribute(attribute)
    subj = _normalize_key(subject)

    if attr in {"region", "cloud_provider"} or any(k in subj for k in ("cloud", "region")):
        return "L1_cloud"
    if attr in {"cidr", "vpc", "ingress", "dns", "cdn"} or any(k in subj for k in ("vpc", "network", "dns", "cdn")):
        return "L2_network"
    if attr in {"cluster_version", "gpu", "replicas", "os"} or any(k in subj for k in ("kubernetes", "k8s", "cluster", "gpu")):
        return "L3_compute"
    if attr in {"python_version", "runtime", "node_version", "port"} or any(k in subj for k in ("server", "runtime")):
        return "L4_runtime"
    if attr in {"database", "postgres_version", "mysql_version", "storage", "backup"} or any(k in subj for k in ("db", "database", "vector", "postgres")):
        return "L5_storage"
    if attr in {"cache", "redis_version"} or any(k in subj for k in ("cache", "redis", "memcached")):
        return "L6_cache"
    if attr in {"broker", "queue", "topic"} or any(k in subj for k in ("bus", "kafka", "rabbit", "queue")):
        return "L7_messaging"
    if attr in {"tls_version", "encryption", "secret", "kms"} or any(k in subj for k in ("vault", "kms", "secret", "tls")):
        return "L8_security"
    if attr in {"pipeline", "embedding", "tokenizer"} or any(k in subj for k in ("embedding", "tokenizer", "nlnet")):
        return "L11_embedding"
    if attr in {"metrics", "audit"} or any(k in subj for k in ("metrics", "prometheus", "telemetry", "audit log")):
        return "L14_telemetry"
    if attr in {"grounding", "ranker"} or any(k in subj for k in ("rag", "context", "hallucination", "guard")):
        return "L13_rag"
    if attr in {"model", "agent_mode"} or any(k in subj for k in ("agent", "orchestrator", "resolver", "conflict")):
        return "L12_agent"
    if any(k in subj for k in ("auth", "gateway", "proxy", "envoy")):
        return "L9_gateway"
    if attr in {"sdk_version", "protocol", "endpoint", "api_version"} or any(k in subj for k in ("worker", "order", "notification", "billing", "service")):
        return "L10_service"
    if attr in {"role", "team", "owner", "ownership", "preference"} or any(k in subj for k in ("alice", "bob", "team", "user", "engineer")):
        return "L15_org"
    return "L16_policy"

DEFAULT_SOURCE_CONFIDENCE: dict[str, float] = {
    "admin": 0.95,
    "devops": 0.92,
    "monitoring": 0.92,
    "official": 0.92,
    "system": 0.90,
    "ci": 0.90,
    "docs": 0.85,
    "user": 0.80,
    "chat": 0.72,
    "slack": 0.72,
    "email": 0.70,
    "rumor": 0.35,
    "unverified": 0.30,
    "unknown": 0.40,
}

# Callback signature: (incoming_dict, existing_list_of_dicts, rule_action, rule_reason) -> (action, reason, decided_by)
SecondOpinionHook = Callable[
    [dict[str, Any], list[dict[str, Any]], str, str],
    tuple[str, str, str],
]


def _normalize_key(value: str | None) -> str:
    return re.sub(r"\s+", " ", (value or "").strip()).lower()


def _normalize_attribute(value: str | None) -> str:
    raw = (value or "").strip().lower()
    return re.sub(r"[^a-z0-9]+", "_", raw).strip("_") or "fact"


def _normalize_date(value: str | dt.date | None) -> str:
    if value is None:
        return dt.date.today().isoformat()
    if isinstance(value, dt.date):
        return value.isoformat()
    return dt.date.fromisoformat(str(value).strip()).isoformat()


def _default_confidence_for_source(source: str, explicit_confidence: float | None) -> float:
    if explicit_confidence is not None:
        return round(max(0.05, min(0.99, float(explicit_confidence))), 4)
    key = _normalize_key(source)
    return DEFAULT_SOURCE_CONFIDENCE.get(key, 0.75)


def _tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", (text or "").lower()))


_VALUE_SYNONYMS: dict[str, str] = {
    "postgres": "postgresql",
    "k8s": "kubernetes",
    "nodejs": "node",
    "node.js": "node",
    "js": "javascript",
    "ts": "typescript",
}

_QUERY_EXPANSIONS: dict[str, set[str]] = {
    "db": {"database", "postgresql", "postgres", "mysql", "sqlite", "redis", "mongo"},
    "database": {"db", "sql", "postgresql", "postgres", "mysql", "sqlite", "redis"},
    "postgres": {"postgresql", "database", "db"},
    "postgresql": {"postgres", "database", "db"},
    "runtime": {"python", "node", "java", "go", "rust", "version"},
    "language": {"python", "node", "java", "go", "rust", "version"},
    "k8s": {"kubernetes", "cluster", "ingress"},
    "kubernetes": {"k8s", "cluster", "ingress"},
    "auth": {"authentication", "oauth2", "jwt", "saml", "oidc", "login"},
    "env": {"environment", "context", "production", "staging"},
}


def _canonical_value_form(text: str) -> str:
    norm = _normalize_key(text)
    tokens = []
    for tok in norm.split():
        # Normalize version prefix like v3.10 -> 3.10
        if re.match(r"^v\d+(?:\.\d+)*$", tok):
            tok = tok[1:]
        tok = _VALUE_SYNONYMS.get(tok, tok)
        tokens.append(tok)
    return " ".join(tokens)


def _expand_tokens(tokens: set[str]) -> set[str]:
    expanded = set(tokens)
    for tok in tokens:
        if tok in _QUERY_EXPANSIONS:
            expanded.update(_QUERY_EXPANSIONS[tok])
        if tok in _VALUE_SYNONYMS:
            expanded.add(_VALUE_SYNONYMS[tok])
    return expanded


@dataclass
class Memory:
    """Single memory node with temporal validity, provenance, and dependencies."""

    id: str
    subject: str
    attribute: str
    value: str
    source: str = "user"
    context: str = "global"
    confidence: float = 0.8
    valid_from: str = field(default_factory=lambda: dt.date.today().isoformat())
    valid_to: str | None = None
    status: str = "current"
    depends_on: list[str] = field(default_factory=list)
    provenance: list[dict[str, Any]] = field(default_factory=list)
    stale_risk: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Edge:
    """Directed relationship edge between two memory nodes."""

    id: str
    source: str
    target: str
    type: str
    reason: str = ""
    created_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AddDecision:
    """Structured result returned by MemoryMesh.add()."""

    action: str
    reason: str
    memory: Memory
    confidence: float
    source: str
    affected_ids: list[str] = field(default_factory=list)
    stale_risk_ids: list[str] = field(default_factory=list)
    decided_by: str = "rules"
    ambiguous: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "reason": self.reason,
            "memory": self.memory.to_dict(),
            "confidence": self.confidence,
            "source": self.source,
            "affected_ids": list(self.affected_ids),
            "stale_risk_ids": list(self.stale_risk_ids),
            "decided_by": self.decided_by,
            "ambiguous": self.ambiguous,
        }


class MemoryMesh:
    """Conflict-aware, temporally valid, provenance-tracked memory graph."""

    def __init__(self) -> None:
        self.memories: dict[str, Memory] = {}
        self.edges: list[Edge] = []
        self.decisions: list[dict[str, Any]] = []
        self._next_memory_num: int = 1
        self._next_edge_num: int = 1
        self._next_decision_num: int = 1

    def _allocate_memory_id(self) -> str:
        mid = f"m{self._next_memory_num}"
        self._next_memory_num += 1
        return mid

    def _allocate_edge_id(self) -> str:
        eid = f"e{self._next_edge_num}"
        self._next_edge_num += 1
        return eid

    def _add_edge(self, source_id: str, target_id: str, edge_type: str, reason: str, created_at: str) -> None:
        # Avoid duplicate identical edges
        for existing in self.edges:
            if existing.source == source_id and existing.target == target_id and existing.type == edge_type:
                return
        self.edges.append(
            Edge(
                id=self._allocate_edge_id(),
                source=source_id,
                target=target_id,
                type=edge_type,
                reason=reason,
                created_at=created_at,
            )
        )

    def _resolve_dependency_targets(self, dep_ref: str) -> list[Memory]:
        """Resolve a dependency string (memory ID, subject, or 'subject.attribute') to active/latest memories."""
        ref_norm = _normalize_key(dep_ref)
        if not ref_norm:
            return []

        if dep_ref in self.memories:
            return [self.memories[dep_ref]]

        # Match "subject.attribute" or "subject:attribute"
        if "." in ref_norm or ":" in ref_norm:
            sep = "." if "." in ref_norm else ":"
            parts = [p.strip() for p in ref_norm.split(sep, 1)]
            if len(parts) == 2:
                subj_ref, attr_ref = parts[0], _normalize_attribute(parts[1])
                matches = [
                    m for m in self.memories.values()
                    if m.status == "current"
                    and _normalize_key(m.subject) == subj_ref
                    and _normalize_attribute(m.attribute) == attr_ref
                ]
                if matches:
                    return matches

        # Match by subject (prefer current memories; fallback to latest historical)
        current_matches = [
            m for m in self.memories.values()
            if m.status == "current" and _normalize_key(m.subject) == ref_norm
        ]
        if current_matches:
            return current_matches

        historical_matches = [
            m for m in self.memories.values()
            if m.status != "rejected" and _normalize_key(m.subject) == ref_norm
        ]
        if historical_matches:
            return [historical_matches[-1]]
        return []

    def _link_dependencies(self, memory: Memory, created_at: str) -> None:
        for dep in memory.depends_on:
            for target in self._resolve_dependency_targets(dep):
                if target.id != memory.id:
                    self._add_edge(
                        memory.id,
                        target.id,
                        "DEPENDS_ON",
                        f"{memory.subject} depends on {dep}",
                        created_at,
                    )

    def _cascade_stale_risk(self, changed_memories: list[Memory], reason_date: str, cause_id: str) -> list[str]:
        """Mark downstream current memories depending on changed_memories as stale_risk=True."""
        stale_ids: list[str] = []
        queue: deque[Memory] = deque(changed_memories)
        visited_roots: set[str] = {m.id for m in changed_memories}

        while queue:
            changed = queue.popleft()
            changed_subj = _normalize_key(changed.subject)
            changed_attr = _normalize_attribute(changed.attribute)
            changed_key = f"{changed_subj}.{changed_attr}"

            for candidate in self.memories.values():
                if candidate.status != "current" or candidate.id in visited_roots:
                    continue
                dep_norms = {_normalize_key(d) for d in candidate.depends_on}
                dep_attr_norms = {
                    f"{_normalize_key(d.split('.', 1)[0])}.{_normalize_attribute(d.split('.', 1)[1])}"
                    for d in candidate.depends_on
                    if "." in d
                }
                depends_on_changed = (
                    _normalize_key(changed.id) in dep_norms
                    or changed_subj in dep_norms
                    or changed_key in dep_norms
                    or changed_key in dep_attr_norms
                )
                if depends_on_changed:
                    if not candidate.stale_risk:
                        candidate.stale_risk = True
                        candidate.provenance.append(
                            {
                                "date": reason_date,
                                "event": "marked_stale",
                                "source": "dependency_cascade",
                                "confidence": candidate.confidence,
                                "note": f"Upstream dependency {changed.id} ({changed.subject}.{changed.attribute}) changed by {cause_id}.",
                            }
                        )
                        stale_ids.append(candidate.id)
                    visited_roots.add(candidate.id)
                    queue.append(candidate)

        return stale_ids

    def _find_matching_memories(self, subject: str, attribute: str) -> list[Memory]:
        subj_norm = _normalize_key(subject)
        attr_norm = _normalize_attribute(attribute)
        return [
            m for m in self.memories.values()
            if m.status == "current"
            and _normalize_key(m.subject) == subj_norm
            and _normalize_attribute(m.attribute) == attr_norm
        ]

    @staticmethod
    def _values_equivalent(val_a: str, val_b: str) -> bool:
        return _canonical_value_form(val_a) == _canonical_value_form(val_b)

    @staticmethod
    def _is_partial_refinement(old_value: str, new_value: str) -> bool:
        old_n = _normalize_key(old_value)
        new_n = _normalize_key(new_value)
        if not old_n or not new_n or old_n == new_n:
            return False
        # Refinement when new value preserves old value and adds scope/detail (e.g. "Python 3.12" -> "Python 3.12 (uvloop)")
        if old_n in new_n and len(new_n) > len(old_n):
            return True
        old_tokens = _tokenize(old_n)
        new_tokens = _tokenize(new_n)
        if len(old_tokens) >= 2 and old_tokens.issubset(new_tokens):
            return True
        return False

    def _record_decision(
        self,
        decision: AddDecision,
        *,
        input_text: str | None = None,
        parsed: dict[str, Any] | None = None,
        extractor: str = "direct",
    ) -> None:
        entry = {
            "id": f"d{self._next_decision_num}",
            "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
            "input_text": input_text or f"{decision.memory.subject} {decision.memory.attribute} = {decision.memory.value}",
            "parsed": parsed
            or {
                "subject": decision.memory.subject,
                "attribute": decision.memory.attribute,
                "value": decision.memory.value,
                "context": decision.memory.context,
                "source": decision.memory.source,
                "date": decision.memory.valid_from,
                "depends_on": list(decision.memory.depends_on),
            },
            "action": decision.action,
            "reason": decision.reason,
            "confidence": decision.confidence,
            "source": decision.source,
            "memory_id": decision.memory.id,
            "affected_ids": list(decision.affected_ids),
            "stale_risk_ids": list(decision.stale_risk_ids),
            "decided_by": decision.decided_by,
            "extractor": extractor,
            "ambiguous": decision.ambiguous,
        }
        self._next_decision_num += 1
        self.decisions.append(entry)

    def add(
        self,
        subject: str,
        attribute: str,
        value: str,
        *,
        source: str = "user",
        context: str = "global",
        confidence: float | None = None,
        valid_from: str | dt.date | None = None,
        date: str | dt.date | None = None,
        depends_on: list[str] | None = None,
        action_hint: str | None = None,
        second_opinion_hook: SecondOpinionHook | None = None,
        input_text: str | None = None,
        parsed: dict[str, Any] | None = None,
        extractor: str = "direct",
    ) -> AddDecision:
        """Add or resolve a memory against existing memories using conflict rules."""
        clean_subject = (subject or "").strip()
        clean_attribute = _normalize_attribute(attribute)
        clean_value = (value or "").strip()
        if not clean_subject or not clean_value:
            raise ValueError("subject and value must be non-empty")

        clean_source = (source or "user").strip() or "user"
        clean_context = _normalize_key(context) or "global"
        effective_date = _normalize_date(valid_from if valid_from is not None else date)
        eff_confidence = _default_confidence_for_source(clean_source, confidence)
        clean_deps = [str(d).strip() for d in (depends_on or []) if str(d).strip()]

        active_matches = self._find_matching_memories(clean_subject, clean_attribute)
        same_context_matches = [m for m in active_matches if _normalize_key(m.context) == clean_context]
        diff_context_matches = [m for m in active_matches if _normalize_key(m.context) != clean_context]

        # 1) Exact corroboration in same context -> REINFORCE (MUST NOT consume a new memory ID)
        for existing in same_context_matches:
            if self._values_equivalent(existing.value, clean_value):
                existing.confidence = round(min(0.99, max(existing.confidence, eff_confidence) + 0.06), 4)
                existing.stale_risk = False
                for dep in clean_deps:
                    if dep not in existing.depends_on:
                        existing.depends_on.append(dep)
                existing.provenance.append(
                    {
                        "date": effective_date,
                        "event": "reinforced",
                        "source": clean_source,
                        "confidence": existing.confidence,
                        "note": f"Corroborated existing value {existing.value!r} by {clean_source}.",
                    }
                )
                self._link_dependencies(existing, effective_date)
                decision = AddDecision(
                    action="REINFORCE",
                    reason=f"Corroborates existing memory {existing.id} ({existing.subject}.{existing.attribute}={existing.value}) in context '{clean_context}'.",
                    memory=existing,
                    confidence=existing.confidence,
                    source=clean_source,
                    affected_ids=[existing.id],
                    decided_by="rules",
                )
                self._record_decision(decision, input_text=input_text, parsed=parsed, extractor=extractor)
                return decision

        # 2) No active conflict in same context
        if not same_context_matches:
            if diff_context_matches:
                # Same subject+attribute exists in a different context -> COEXIST
                action = "COEXIST"
                reason = (
                    f"Coexists with {', '.join(m.id for m in diff_context_matches)} because context "
                    f"'{clean_context}' differs from {[m.context for m in diff_context_matches]}."
                )
                new_mem = self._create_and_store_memory(
                    subject=clean_subject,
                    attribute=clean_attribute,
                    value=clean_value,
                    source=clean_source,
                    context=clean_context,
                    confidence=eff_confidence,
                    valid_from=effective_date,
                    status="current",
                    depends_on=clean_deps,
                    event="created_coexist",
                    note=reason,
                )
                for target in diff_context_matches:
                    self._add_edge(new_mem.id, target.id, "COEXIST", reason, effective_date)
                self._link_dependencies(new_mem, effective_date)
                decision = AddDecision(
                    action=action,
                    reason=reason,
                    memory=new_mem,
                    confidence=eff_confidence,
                    source=clean_source,
                    affected_ids=[m.id for m in diff_context_matches],
                    decided_by="rules",
                )
                self._record_decision(decision, input_text=input_text, parsed=parsed, extractor=extractor)
                return decision

            # Brand-new fact -> ADD
            reason = f"New memory for {clean_subject}.{clean_attribute} in context '{clean_context}'."
            new_mem = self._create_and_store_memory(
                subject=clean_subject,
                attribute=clean_attribute,
                value=clean_value,
                source=clean_source,
                context=clean_context,
                confidence=eff_confidence,
                valid_from=effective_date,
                status="current",
                depends_on=clean_deps,
                event="created",
                note=reason,
            )
            self._link_dependencies(new_mem, effective_date)
            decision = AddDecision(
                action="ADD",
                reason=reason,
                memory=new_mem,
                confidence=eff_confidence,
                source=clean_source,
                decided_by="rules",
            )
            self._record_decision(decision, input_text=input_text, parsed=parsed, extractor=extractor)
            return decision

        # 3) Same (subject, attribute, context) with a DIFFERENT value -> evaluate conflict
        primary_existing = same_context_matches[-1]
        hint = (action_hint or "").strip().upper()
        ambiguous = False
        decided_by = "rules"

        if hint in VALID_ACTIONS:
            action = hint
            reason = f"Explicit action hint '{hint}' applied against {primary_existing.id}."
        elif effective_date < primary_existing.valid_from:
            action = "REJECT"
            reason = (
                f"Rejected stale update ({effective_date}) older than active memory "
                f"{primary_existing.id} ({primary_existing.valid_from})."
            )
        elif primary_existing.confidence - eff_confidence >= 0.25:
            action = "REJECT"
            reason = (
                f"Rejected low-confidence claim ({eff_confidence:.2f} from '{clean_source}') "
                f"contradicting higher-confidence {primary_existing.id} ({primary_existing.confidence:.2f} from '{primary_existing.source}')."
            )
        elif self._is_partial_refinement(primary_existing.value, clean_value):
            action = "MODIFY"
            reason = (
                f"Modifies and refines {primary_existing.id} from {primary_existing.value!r} to {clean_value!r}."
            )
        elif effective_date > primary_existing.valid_from:
            action = "REPLACE"
            reason = (
                f"Newer fact ({effective_date}) replaces {primary_existing.id} "
                f"({primary_existing.value!r} -> {clean_value!r}) in context '{clean_context}'."
            )
        else:
            # Same date, differing values, comparable confidence -> ambiguous conflict!
            ambiguous = True
            if eff_confidence >= primary_existing.confidence:
                action = "REPLACE"
                reason = (
                    f"Ambiguous same-date conflict with {primary_existing.id}; rule fallback replaces "
                    f"with incoming value {clean_value!r} (confidence {eff_confidence:.2f} >= {primary_existing.confidence:.2f})."
                )
            else:
                action = "COEXIST"
                reason = (
                    f"Ambiguous same-date conflict with {primary_existing.id} across sources "
                    f"('{clean_source}' vs '{primary_existing.source}'); rule fallback keeps both."
                )

            if second_opinion_hook is not None:
                incoming_payload = {
                    "subject": clean_subject,
                    "attribute": clean_attribute,
                    "value": clean_value,
                    "context": clean_context,
                    "source": clean_source,
                    "confidence": eff_confidence,
                    "valid_from": effective_date,
                    "depends_on": clean_deps,
                }
                existing_payloads = [m.to_dict() for m in same_context_matches]
                hook_action, hook_reason, hook_decider = second_opinion_hook(
                    incoming_payload,
                    existing_payloads,
                    action,
                    reason,
                )
                if hook_action in VALID_ACTIONS and hook_reason.strip():
                    action = hook_action
                    reason = hook_reason.strip()
                    decided_by = hook_decider

        # Apply the resolved conflict action
        if action == "REJECT":
            rejected_mem = self._create_and_store_memory(
                subject=clean_subject,
                attribute=clean_attribute,
                value=clean_value,
                source=clean_source,
                context=clean_context,
                confidence=eff_confidence,
                valid_from=effective_date,
                valid_to=effective_date,
                status="rejected",
                depends_on=clean_deps,
                event="rejected",
                note=reason,
            )
            self._add_edge(rejected_mem.id, primary_existing.id, "REJECT", reason, effective_date)
            decision = AddDecision(
                action="REJECT",
                reason=reason,
                memory=rejected_mem,
                confidence=eff_confidence,
                source=clean_source,
                affected_ids=[primary_existing.id],
                decided_by=decided_by,
                ambiguous=ambiguous,
            )
            self._record_decision(decision, input_text=input_text, parsed=parsed, extractor=extractor)
            return decision

        if action == "COEXIST":
            coexist_mem = self._create_and_store_memory(
                subject=clean_subject,
                attribute=clean_attribute,
                value=clean_value,
                source=clean_source,
                context=clean_context,
                confidence=eff_confidence,
                valid_from=effective_date,
                status="current",
                depends_on=clean_deps,
                event="created_coexist",
                note=reason,
            )
            for target in same_context_matches:
                self._add_edge(coexist_mem.id, target.id, "COEXIST", reason, effective_date)
            self._link_dependencies(coexist_mem, effective_date)
            decision = AddDecision(
                action="COEXIST",
                reason=reason,
                memory=coexist_mem,
                confidence=eff_confidence,
                source=clean_source,
                affected_ids=[m.id for m in same_context_matches],
                decided_by=decided_by,
                ambiguous=ambiguous,
            )
            self._record_decision(decision, input_text=input_text, parsed=parsed, extractor=extractor)
            return decision

        if action == "REINFORCE":
            primary_existing.confidence = round(min(0.99, max(primary_existing.confidence, eff_confidence) + 0.06), 4)
            primary_existing.provenance.append(
                {
                    "date": effective_date,
                    "event": "reinforced",
                    "source": clean_source,
                    "confidence": primary_existing.confidence,
                    "note": reason,
                }
            )
            decision = AddDecision(
                action="REINFORCE",
                reason=reason,
                memory=primary_existing,
                confidence=primary_existing.confidence,
                source=clean_source,
                affected_ids=[primary_existing.id],
                decided_by=decided_by,
                ambiguous=ambiguous,
            )
            self._record_decision(decision, input_text=input_text, parsed=parsed, extractor=extractor)
            return decision

        # REPLACE or MODIFY -> transition old same-context active memories to historical and cascade stale_risk
        edge_type = "MODIFY" if action == "MODIFY" else "REPLACE"
        inherited_deps = list(clean_deps)
        for old in same_context_matches:
            for d in old.depends_on:
                if d not in inherited_deps and action == "MODIFY":
                    inherited_deps.append(d)

        new_mem = self._create_and_store_memory(
            subject=clean_subject,
            attribute=clean_attribute,
            value=clean_value,
            source=clean_source,
            context=clean_context,
            confidence=eff_confidence,
            valid_from=effective_date,
            status="current",
            depends_on=inherited_deps,
            event="modified" if action == "MODIFY" else "created_replacement",
            note=reason,
        )

        affected_ids: list[str] = []
        for old in same_context_matches:
            old.status = "historical"
            old.valid_to = effective_date
            old.provenance.append(
                {
                    "date": effective_date,
                    "event": "modified" if action == "MODIFY" else "superseded",
                    "source": clean_source,
                    "confidence": eff_confidence,
                    "note": f"{edge_type} by {new_mem.id} ({new_mem.value!r}).",
                }
            )
            self._add_edge(new_mem.id, old.id, edge_type, reason, effective_date)
            affected_ids.append(old.id)

        self._link_dependencies(new_mem, effective_date)
        stale_ids = self._cascade_stale_risk(same_context_matches, effective_date, new_mem.id)

        decision = AddDecision(
            action=action,
            reason=reason,
            memory=new_mem,
            confidence=eff_confidence,
            source=clean_source,
            affected_ids=affected_ids,
            stale_risk_ids=stale_ids,
            decided_by=decided_by,
            ambiguous=ambiguous,
        )
        self._record_decision(decision, input_text=input_text, parsed=parsed, extractor=extractor)
        return decision

    def _create_and_store_memory(
        self,
        *,
        subject: str,
        attribute: str,
        value: str,
        source: str,
        context: str,
        confidence: float,
        valid_from: str,
        status: str,
        depends_on: list[str],
        event: str,
        note: str,
        valid_to: str | None = None,
    ) -> Memory:
        mid = self._allocate_memory_id()
        mem = Memory(
            id=mid,
            subject=subject,
            attribute=attribute,
            value=value,
            source=source,
            context=context,
            confidence=confidence,
            valid_from=valid_from,
            valid_to=valid_to,
            status=status,
            depends_on=list(depends_on),
            provenance=[
                {
                    "date": valid_from,
                    "event": event,
                    "source": source,
                    "confidence": confidence,
                    "note": note,
                }
            ],
            stale_risk=False,
        )
        self.memories[mid] = mem
        return mem

    def as_of(
        self,
        date: str | dt.date,
        *,
        subject: str | None = None,
        context: str | None = None,
        include_rejected: bool = False,
    ) -> list[Memory]:
        """Return memories that were valid as of `date` (YYYY-MM-DD)."""
        target_date = _normalize_date(date)
        subj_filter = _normalize_key(subject) if subject else None
        ctx_filter = _normalize_key(context) if context else None

        results: list[Memory] = []
        for mem in self.memories.values():
            if not include_rejected and mem.status == "rejected":
                continue
            if mem.status == "rejected":
                if mem.valid_from > target_date:
                    continue
            else:
                if mem.valid_from > target_date:
                    continue
                if mem.valid_to is not None and target_date >= mem.valid_to:
                    continue

            if subj_filter and _normalize_key(mem.subject) != subj_filter:
                continue
            if ctx_filter and _normalize_key(mem.context) not in (ctx_filter, "global"):
                continue
            results.append(mem)

        return sorted(results, key=lambda m: (m.valid_from, m.id))

    def retrieve(
        self,
        query: str,
        *,
        context: str | None = None,
        date: str | dt.date | None = None,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        """Context-aware ranked retrieval combining relevance, context match, confidence, and recency."""
        target_date = _normalize_date(date) if date is not None else None
        ctx_norm = _normalize_key(context) if context else None

        if target_date is not None:
            candidates = self.as_of(target_date, include_rejected=False)
        else:
            candidates = [m for m in self.memories.values() if m.status == "current"]

        if not candidates:
            return []

        q_tokens = _tokenize(query)
        q_expanded = _expand_tokens(q_tokens)
        q_norm = _normalize_key(query)

        dates = sorted(dt.date.fromisoformat(m.valid_from) for m in candidates)
        min_d, max_d = dates[0], dates[-1]
        span_days = max(1, (max_d - min_d).days)

        scored: list[dict[str, Any]] = []
        for mem in candidates:
            doc_text = f"{mem.subject} {mem.attribute.replace('_', ' ')} {mem.value} {mem.context} {' '.join(mem.depends_on)}"
            doc_tokens = _expand_tokens(_tokenize(doc_text))

            if q_tokens:
                exact_overlap = len(q_tokens & doc_tokens) / len(q_tokens)
                expanded_overlap = len(q_expanded & doc_tokens) / max(1, len(q_expanded))
                fuzzy_best = max(
                    (
                        difflib.SequenceMatcher(None, qt, dt_tok).ratio()
                        for qt in q_tokens
                        for dt_tok in doc_tokens
                    ),
                    default=0.0,
                )
                fuzzy_bonus = 0.15 if fuzzy_best >= 0.84 and exact_overlap == 0.0 else 0.0
                subj_bonus = 0.25 if _normalize_key(mem.subject) in q_norm else 0.0
                attr_bonus = 0.15 if _normalize_key(mem.attribute.replace("_", " ")) in q_norm else 0.0
                relevance = min(
                    1.0,
                    max(exact_overlap * 0.75, expanded_overlap * 0.65) + fuzzy_bonus + subj_bonus + attr_bonus,
                )
            else:
                relevance = 0.5

            if q_tokens and relevance < 0.08:
                continue

            mem_ctx = _normalize_key(mem.context)
            if ctx_norm:
                if mem_ctx == ctx_norm:
                    context_score = 1.0
                elif mem_ctx == "global":
                    context_score = 0.65
                else:
                    context_score = 0.2
            else:
                context_score = 0.8 if mem_ctx == "global" else 0.75

            recency_days = (dt.date.fromisoformat(mem.valid_from) - min_d).days
            recency_score = recency_days / span_days if max_d > min_d else 1.0
            stale_penalty = 0.1 if mem.stale_risk else 0.0

            total_score = round(
                max(
                    0.0,
                    0.45 * relevance
                    + 0.25 * context_score
                    + 0.20 * mem.confidence
                    + 0.10 * recency_score
                    - stale_penalty,
                ),
                4,
            )

            scored.append(
                {
                    "memory": mem.to_dict(),
                    "score": total_score,
                    "breakdown": {
                        "relevance": round(relevance, 4),
                        "context_match": round(context_score, 4),
                        "confidence": round(mem.confidence, 4),
                        "recency": round(recency_score, 4),
                        "stale_penalty": stale_penalty,
                    },
                }
            )

        scored.sort(key=lambda item: (item["score"], item["memory"]["confidence"], item["memory"]["valid_from"]), reverse=True)
        return scored[: max(1, limit)]

    def build_context_pack(
        self,
        query: str,
        *,
        context: str | None = None,
        date: str | dt.date | None = None,
        limit: int = 5,
    ) -> dict[str, Any]:
        """Build a grounded, conflict-filtered LLM prompt context block with provenance citations."""
        target_date = _normalize_date(date) if date is not None else None
        hits = self.retrieve(query, context=context, date=target_date, limit=limit)

        matched_subjects = {_normalize_key(h["memory"]["subject"]) for h in hits}
        excluded: list[dict[str, Any]] = []
        for mem in self.memories.values():
            if _normalize_key(mem.subject) in matched_subjects and mem.status in ("historical", "rejected"):
                excluded.append(
                    {
                        "id": mem.id,
                        "subject": mem.subject,
                        "attribute": mem.attribute,
                        "value": mem.value,
                        "status": mem.status,
                        "valid_from": mem.valid_from,
                        "valid_to": mem.valid_to,
                    }
                )

        stale_warnings = [
            f"{h['memory']['id']} ({h['memory']['subject']}.{h['memory']['attribute']}) has stale_risk=True due to an upstream dependency change."
            for h in hits
            if h["memory"].get("stale_risk")
        ]

        lines = [
            f"### MemoryMesh Grounded Context (query={query!r}, context={context or 'any'}, as_of={target_date or 'current'})",
            "Active Verified Facts:",
        ]
        if hits:
            for h in hits:
                m = h["memory"]
                stale_note = " [STALE_RISK]" if m.get("stale_risk") else ""
                lines.append(
                    f"- [{m['id']} | score={h['score']:.2f} | conf={int(round(m['confidence'] * 100))}% | "
                    f"ctx={m['context']} | src={m['source']} | since={m['valid_from']}{stale_note}] "
                    f"{m['subject']}.{m['attribute']} = {m['value']}"
                )
        else:
            lines.append("- (No active matching memories)")

        if stale_warnings:
            lines.append("\nStale Dependency Warnings:")
            for w in stale_warnings:
                lines.append(f"- {w}")

        if excluded:
            lines.append("\nExcluded Historical / Rejected Claims (do NOT treat as current truth):")
            for ex in excluded[:6]:
                lines.append(
                    f"- [{ex['id']} | {ex['status'].upper()} | {ex['valid_from']}..{ex['valid_to'] or 'rejected'}] "
                    f"{ex['subject']}.{ex['attribute']} = {ex['value']}"
                )

        return {
            "query": query,
            "context": context,
            "as_of": target_date,
            "facts": hits,
            "stale_risk_warnings": stale_warnings,
            "excluded_conflicts": excluded[:6],
            "prompt_block": "\n".join(lines),
        }

    def graph(self, *, as_of: str | dt.date | None = None, layer: str | None = None) -> dict[str, Any]:
        """Export nodes and edges for visualization, optionally snapped to `as_of` and filtered by `layer`."""
        target_date = _normalize_date(as_of) if as_of is not None else None
        layer_filter = (layer or "").strip() or None
        nodes: list[dict[str, Any]] = []
        visible_ids: set[str] = set()

        for mem in self.memories.values():
            if target_date is not None and mem.valid_from > target_date:
                continue

            mem_layer = infer_memory_layer(mem.subject, mem.attribute)
            if layer_filter and mem_layer != layer_filter:
                continue

            node_dict = mem.to_dict()
            node_dict["layer"] = mem_layer
            if target_date is not None:
                if mem.status == "rejected":
                    node_dict["status"] = "rejected"
                    node_dict["stale_risk"] = False
                elif mem.valid_to is not None and target_date >= mem.valid_to:
                    node_dict["status"] = "historical"
                    node_dict["stale_risk"] = False
                else:
                    node_dict["status"] = "current"
                    # Recompute whether stale_risk had already occurred on/before target_date
                    stale_on_date = any(
                        p.get("event") == "marked_stale" and str(p.get("date", "")) <= target_date
                        for p in mem.provenance
                    )
                    node_dict["stale_risk"] = stale_on_date

            visible_ids.add(mem.id)
            nodes.append(node_dict)

        edges = [
            e.to_dict()
            for e in self.edges
            if e.source in visible_ids and e.target in visible_ids
            and (target_date is None or not e.created_at or e.created_at <= target_date)
        ]

        all_dates = sorted({m.valid_from for m in self.memories.values()})
        layers_summary = {
            layer_def["id"]: sum(1 for n in nodes if n["layer"] == layer_def["id"])
            for layer_def in GRAPH_LAYERS
        }
        summary = {
            "total": len(nodes),
            "current": sum(1 for n in nodes if n["status"] == "current"),
            "historical": sum(1 for n in nodes if n["status"] == "historical"),
            "rejected": sum(1 for n in nodes if n["status"] == "rejected"),
            "stale_risk": sum(1 for n in nodes if n["status"] == "current" and n.get("stale_risk")),
            "edges": len(edges),
            "timeline_dates": all_dates,
            "as_of": target_date,
            "layers": list(GRAPH_LAYERS),
            "layers_summary": layers_summary,
        }
        return {"nodes": nodes, "edges": edges, "summary": summary}

    def get_provenance(self, memory_id: str) -> list[dict[str, Any]]:
        if memory_id not in self.memories:
            raise KeyError(f"Unknown memory id: {memory_id}")
        return list(self.memories[memory_id].provenance)
