"""Gemini-powered free-text memory parser with strict JSON validation, retries, and rule fallback.

Converts natural-language statements into structured MemoryMesh payloads:
    {subject, attribute, value, context, source, date, depends_on}
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import os
import re
import time
from typing import Any, Literal

from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types
from pydantic import BaseModel, Field, ValidationError, field_validator

logger = logging.getLogger(__name__)

DEFAULT_FLASH_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
DEFAULT_CONTEXT = "global"
DEFAULT_SOURCE = "user"


class ParsedMemory(BaseModel):
    """Structured representation of a memory extracted from free text."""

    subject: str = Field(..., min_length=1, description="Primary entity or actor, e.g. 'Server A'")
    attribute: str = Field(..., min_length=1, description="Normalized snake_case property, e.g. 'python_version'")
    value: str = Field(..., min_length=1, description="Value of the attribute, e.g. '3.12'")
    context: str = Field(default=DEFAULT_CONTEXT, min_length=1, description="Scope/environment such as 'production', 'staging', 'work', or 'global'")
    source: str = Field(default=DEFAULT_SOURCE, min_length=1, description="Originating actor, system, or channel")
    date: str = Field(..., description="Effective ISO date YYYY-MM-DD")
    depends_on: list[str] = Field(default_factory=list, description="Related memory subjects or dependency identifiers")

    @field_validator("subject", "value", "context", "source", mode="before")
    @classmethod
    def _clean_non_empty_text(cls, v: Any, info: Any) -> str:
        if v is None:
            if info.field_name == "context":
                return DEFAULT_CONTEXT
            if info.field_name == "source":
                return DEFAULT_SOURCE
            raise ValueError(f"{info.field_name} must not be None")
        text = str(v).strip()
        if not text:
            if info.field_name == "context":
                return DEFAULT_CONTEXT
            if info.field_name == "source":
                return DEFAULT_SOURCE
            raise ValueError(f"{info.field_name} must not be empty")
        return text

    @field_validator("attribute", mode="before")
    @classmethod
    def _normalize_attribute(cls, v: Any) -> str:
        if v is None:
            raise ValueError("attribute must not be None")
        raw = str(v).strip().lower()
        normalized = re.sub(r"[^a-z0-9]+", "_", raw).strip("_")
        if not normalized:
            raise ValueError("attribute must contain alphanumeric characters")
        return normalized

    @field_validator("date", mode="before")
    @classmethod
    def _validate_iso_date(cls, v: Any) -> str:
        if v is None:
            raise ValueError("date must not be None")
        text = str(v).strip()
        try:
            parsed = dt.date.fromisoformat(text)
        except ValueError as exc:
            raise ValueError(f"date must be YYYY-MM-DD, got {text!r}") from exc
        return parsed.isoformat()

    @field_validator("depends_on", mode="before")
    @classmethod
    def _normalize_depends_on(cls, v: Any) -> list[str]:
        if v is None:
            return []
        if isinstance(v, str):
            items = [part.strip() for part in v.split(",")]
        elif isinstance(v, (list, tuple, set)):
            items = [str(item).strip() for item in v if item is not None]
        else:
            raise ValueError("depends_on must be a list of strings")
        deduped: list[str] = []
        seen: set[str] = set()
        for item in items:
            if item and item not in seen:
                seen.add(item)
                deduped.append(item)
        return deduped


class ParseOutcome(BaseModel):
    """Parser result including provenance of whether Gemini or rule fallback ran."""

    memory: ParsedMemory
    extractor: Literal["gemini", "rule_fallback"]
    attempts: int = 1
    error: str | None = None


_PARSER_SYSTEM_INSTRUCTION = """You extract structured AI memory records from natural language.
Return ONLY valid JSON matching the requested schema with fields:
- subject: concise entity name (e.g. "Server A", "Alice", "Auth Service")
- attribute: normalized snake_case attribute name. Use consistent canonical names across updates:
  * "Server A uses Python 3.10" and "Server A migrated to Python 3.12" -> attribute "python_version", value "3.10" / "3.12"
  * database choices -> "database"
  * deployment environment/region -> "region" or "environment"
  * roles/titles -> "role"
  * preferences -> "preference_<topic>" or "<topic>"
- value: the concise value string
- context: scope/environment (e.g. "production", "staging", "work", "personal", or "global" if unspecified)
- source: who/what reported this (e.g. "devops", "monitoring", "user", or "user" if unspecified)
- date: effective date in strict YYYY-MM-DD format; use the provided reference date if none is stated in the text
- depends_on: list of entity/service/memory names this fact depends on (empty list [] if none)
"""

# Common tech tokens whose versions map cleanly to `<tech>_version`.
_KNOWN_VERSIONED_TECH = {
    "python": "python_version",
    "node": "node_version",
    "nodejs": "node_version",
    "node.js": "node_version",
    "postgres": "postgres_version",
    "postgresql": "postgres_version",
    "mysql": "mysql_version",
    "redis": "redis_version",
    "react": "react_version",
    "docker": "docker_version",
    "kubernetes": "kubernetes_version",
    "k8s": "kubernetes_version",
    "java": "java_version",
    "go": "go_version",
    "golang": "go_version",
    "rust": "rust_version",
    "fastapi": "fastapi_version",
    "django": "django_version",
    "ubuntu": "ubuntu_version",
}

_DATABASE_VALUES = ("postgresql", "postgres", "mysql", "sqlite", "mongodb", "mongo", "redis", "dynamodb", "cockroachdb")
_SEARCH_ENGINES = ("opensearch", "elasticsearch", "solr", "algolia", "typesense")
_CLOUD_PROVIDERS = ("aws", "gcp", "azure", "cloudflare", "vercel", "heroku")

_MONTHS = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}


def _strip_json_fences(raw: str) -> str:
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def _resolve_reference_date(reference_date: str | dt.date | None) -> dt.date:
    if reference_date is None:
        return dt.date.today()
    if isinstance(reference_date, dt.date):
        return reference_date
    return dt.date.fromisoformat(str(reference_date).strip())


def _extract_date_from_text(text: str, ref_date: dt.date) -> tuple[str, str]:
    """Extract an ISO date from text and return (iso_date, remaining_text)."""
    # Explicit bracket tag e.g. [date: 2026-12-01]
    tag_match = re.search(r"\[(?:date|as_of)\s*:\s*(\d{4}-\d{2}-\d{2})\]", text, flags=re.IGNORECASE)
    if tag_match:
        try:
            parsed = dt.date.fromisoformat(tag_match.group(1))
            cleaned = (text[:tag_match.start()] + text[tag_match.end():]).strip()
            return parsed.isoformat(), cleaned
        except ValueError:
            pass

    # Standalone or prefixed ISO date: "on 2026-11-15", "as of 2026-11-15", "since 2026-11-15"
    iso_match = re.search(
        r"\b(?:(?:on|as of|since|effective|from)\s+)?(\d{4}-\d{2}-\d{2})\b",
        text,
        flags=re.IGNORECASE,
    )
    if iso_match:
        try:
            parsed = dt.date.fromisoformat(iso_match.group(1))
            cleaned = (text[:iso_match.start()] + " " + text[iso_match.end():]).strip()
            return parsed.isoformat(), cleaned
        except ValueError:
            pass

    # Month Day, Year e.g. "on Dec 1, 2026"
    mdy_match = re.search(
        r"\b(?:on\s+)?([A-Za-z]{3,9})\s+(\d{1,2}),?\s+(\d{4})\b",
        text,
        flags=re.IGNORECASE,
    )
    if mdy_match and mdy_match.group(1).lower() in _MONTHS:
        month = _MONTHS[mdy_match.group(1).lower()]
        day = int(mdy_match.group(2))
        year = int(mdy_match.group(3))
        try:
            parsed = dt.date(year, month, day)
            cleaned = (text[:mdy_match.start()] + " " + text[mdy_match.end():]).strip()
            return parsed.isoformat(), cleaned
        except ValueError:
            pass

    if re.search(r"\byesterday\b", text, flags=re.IGNORECASE):
        cleaned = re.sub(r"\byesterday\b", "", text, flags=re.IGNORECASE).strip()
        return (ref_date - dt.timedelta(days=1)).isoformat(), cleaned

    if re.search(r"\btoday\b", text, flags=re.IGNORECASE):
        cleaned = re.sub(r"\btoday\b", "", text, flags=re.IGNORECASE).strip()
        return ref_date.isoformat(), cleaned

    return ref_date.isoformat(), text


def _extract_metadata_tags(
    text: str,
    default_context: str,
    default_source: str,
) -> tuple[str, str, list[str], str]:
    """Extract context, source, and depends_on cues from text, returning remaining text."""
    context = default_context
    source = default_source
    depends_on: list[str] = []
    cleaned = text

    # Bracketed metadata: [context: production] [source: devops] [depends_on: Auth, DB]
    ctx_tag = re.search(r"\[context\s*:\s*([^\]]+)\]", cleaned, flags=re.IGNORECASE)
    if ctx_tag:
        context = ctx_tag.group(1).strip()
        cleaned = (cleaned[:ctx_tag.start()] + " " + cleaned[ctx_tag.end():]).strip()

    src_tag = re.search(r"\[source\s*:\s*([^\]]+)\]", cleaned, flags=re.IGNORECASE)
    if src_tag:
        source = src_tag.group(1).strip()
        cleaned = (cleaned[:src_tag.start()] + " " + cleaned[src_tag.end():]).strip()

    dep_tag = re.search(r"\[depends_on\s*:\s*([^\]]+)\]", cleaned, flags=re.IGNORECASE)
    if dep_tag:
        depends_on.extend(p.strip() for p in dep_tag.group(1).split(",") if p.strip())
        cleaned = (cleaned[:dep_tag.start()] + " " + cleaned[dep_tag.end():]).strip()

    # Natural-language source cues: "according to X", "reported by X", ", from X"
    src_phrase = re.search(
        r"(?:(?:,|;|\s|^)(?:according to|reported by|per)|(?:,|;)\s*from)\s+([A-Za-z0-9_.\- ]{2,40}?)(?=[,.;]|$)",
        cleaned,
        flags=re.IGNORECASE,
    )
    if src_phrase and source == default_source:
        candidate_src = src_phrase.group(1).strip()
        # Avoid capturing values like "migrated from Python 3.10"
        before_match = cleaned[:src_phrase.start()].lower()
        if not before_match.rstrip().endswith(("migrated", "upgraded", "moved", "switched", "changed")):
            source = candidate_src
            cleaned = (cleaned[:src_phrase.start()] + " " + cleaned[src_phrase.end():]).strip()

    # Natural-language context cues: "in production", "in staging", "for dev", "at work"
    if context == default_context:
        ctx_phrase = re.search(
            r"\b(?:(?:in|on|for|under|during)\s+(production|prod|staging|stage|development|dev|testing|test|work|personal|local)|at\s+(work|office|home))\b",
            cleaned,
            flags=re.IGNORECASE,
        )
        if ctx_phrase:
            ctx_map = {
                "prod": "production",
                "stage": "staging",
                "dev": "development",
                "test": "testing",
                "office": "work",
                "home": "personal",
            }
            raw_ctx = (ctx_phrase.group(1) or ctx_phrase.group(2)).lower()
            context = ctx_map.get(raw_ctx, raw_ctx)
            cleaned = (cleaned[:ctx_phrase.start()] + " " + cleaned[ctx_phrase.end():]).strip()

    # Dependency phrases: "; depends on X, Y" or "which depends on X" or "requires X"
    dep_phrase = re.search(
        r"(?:[;,]|\bwhich)?\s*\b(?:depends on|relying on|relies on|requires|built on)\s+([A-Za-z0-9_.\-, ]+?)(?:[.]|$)",
        cleaned,
        flags=re.IGNORECASE,
    )
    if dep_phrase:
        raw_deps = re.split(r"\s*(?:,|and)\s*", dep_phrase.group(1).strip())
        for dep in raw_deps:
            dep_clean = dep.strip(" .;,")
            if dep_clean:
                depends_on.append(dep_clean)
        cleaned = (cleaned[:dep_phrase.start()] + " " + cleaned[dep_phrase.end():]).strip()

    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ,;.")
    return context, source, depends_on, cleaned


def _infer_attribute_and_value(raw_verb: str, raw_value: str) -> tuple[str, str]:
    """Normalize (attribute, value) from a matched verb and value phrase."""
    val = raw_value.strip(" .;,")
    val_lower = val.lower()
    if any(se in val_lower for se in _SEARCH_ENGINES):
        return "search_engine", val
    if re.match(r"^tls\s+v?\d+(?:\.\d+)*$", val_lower):
        return "tls_version", val

    # Check for "<Tech> <Version>" e.g. "Python 3.12", "Node.js 20.1"
    ver_match = re.match(r"^([A-Za-z0-9.]+)\s+v?(\d+(?:\.\d+)*[A-Za-z0-9\-]*)$", val, flags=re.IGNORECASE)
    if ver_match:
        tech_key = ver_match.group(1).lower()
        version = ver_match.group(2)
        if tech_key in _KNOWN_VERSIONED_TECH:
            return _KNOWN_VERSIONED_TECH[tech_key], version
        return f"{re.sub(r'[^a-z0-9]+', '_', tech_key).strip('_')}_version", version

    if any(db in val_lower for db in _DATABASE_VALUES):
        return "database", val
    if any(cloud in val_lower.split() for cloud in _CLOUD_PROVIDERS):
        return "cloud_provider", val

    verb_clean = raw_verb.strip().lower()
    verb_map = {
        "uses": "technology",
        "use": "technology",
        "runs": "runtime",
        "run": "runtime",
        "runs on": "platform",
        "migrated to": "technology",
        "upgraded to": "technology",
        "switched to": "technology",
        "moved to": "technology",
        "prefers": "preference",
        "prefer": "preference",
        "likes": "preference",
        "works at": "employer",
        "lives in": "location",
        "located in": "location",
        "deployed in": "region",
        "deployed to": "region",
        "hosted on": "host",
        "speaks": "language",
        "owns": "ownership",
        "is": "status",
        "was": "status",
    }
    return verb_map.get(verb_clean, re.sub(r"[^a-z0-9]+", "_", verb_clean).strip("_") or "fact"), val


def extract_with_rules(
    text: str,
    *,
    default_context: str = DEFAULT_CONTEXT,
    default_source: str = DEFAULT_SOURCE,
    reference_date: str | dt.date | None = None,
) -> ParsedMemory:
    """Deterministic regex/rule fallback extractor for free-text memories.

    Never makes network calls and always returns a validated ParsedMemory
    (raising ValueError only if ``text`` is empty/whitespace).
    """
    if not text or not text.strip():
        raise ValueError("Input text must not be empty")

    ref_date = _resolve_reference_date(reference_date)
    iso_date, remaining = _extract_date_from_text(text.strip(), ref_date)
    context, source, depends_on, clause = _extract_metadata_tags(remaining, default_context, default_source)
    if not clause:
        clause = text.strip()

    # Pattern 1: Structured key/value e.g. "Server A: python_version = 3.12"
    kv_match = re.match(
        r"^([A-Za-z0-9_.\- ]+?)\s*:\s*([A-Za-z0-9_ \-]+?)\s*(?:=|:|is)\s*(.+)$",
        clause,
        flags=re.IGNORECASE,
    )
    if kv_match:
        return ParsedMemory(
            subject=kv_match.group(1).strip(),
            attribute=kv_match.group(2).strip(),
            value=kv_match.group(3).strip(" ."),
            context=context,
            source=source,
            date=iso_date,
            depends_on=depends_on,
        )

    # Pattern 2: Possessive "<Subject>'s <attribute> is/was <value>"
    poss_match = re.match(
        r"^(.+?)'s\s+([A-Za-z0-9_ \-]+?)\s+(?:is|was|changed to|became|set to)\s+(.+)$",
        clause,
        flags=re.IGNORECASE,
    )
    if poss_match:
        return ParsedMemory(
            subject=poss_match.group(1).strip(),
            attribute=poss_match.group(2).strip(),
            value=poss_match.group(3).strip(" ."),
            context=context,
            source=source,
            date=iso_date,
            depends_on=depends_on,
        )

    # Pattern 3: "The <attribute> of <Subject> is/was <value>"
    of_match = re.match(
        r"^(?:the\s+)?([A-Za-z0-9_ \-]+?)\s+of\s+([A-Za-z0-9_.\- ]+?)\s+(?:is|was|changed to|set to)\s+(.+)$",
        clause,
        flags=re.IGNORECASE,
    )
    if of_match:
        return ParsedMemory(
            subject=of_match.group(2).strip(),
            attribute=of_match.group(1).strip(),
            value=of_match.group(3).strip(" ."),
            context=context,
            source=source,
            date=iso_date,
            depends_on=depends_on,
        )

    # Pattern 4: Migration/upgrade with optional "from X to Y": "<Subject> migrated from X to Y"
    mig_from_to = re.match(
        r"^(.+?)\s+(?:now\s+)?(migrated|upgraded|switched|moved|changed)\s+from\s+.+?\s+to\s+(.+)$",
        clause,
        flags=re.IGNORECASE,
    )
    if mig_from_to:
        subj = mig_from_to.group(1).strip()
        verb = f"{mig_from_to.group(2).lower()} to"
        attr, val = _infer_attribute_and_value(verb, mig_from_to.group(3))
        return ParsedMemory(
            subject=subj,
            attribute=attr,
            value=val,
            context=context,
            source=source,
            date=iso_date,
            depends_on=depends_on,
        )

    # Pattern 5: "<Subject> <verb> <value>"
    verb_pattern = (
        r"^(.+?)\s+(?:now\s+|currently\s+)?"
        r"(migrated to|migrated onto|upgraded to|upgraded onto|switched over to|switched to|moved onto|moved to|deployed in|deployed to|hosted on|"
        r"runs on|works at|lives in|located in|uses|use|runs|run|prefers|prefer|likes|speaks|owns|is|was)\s+"
        r"(.+)$"
    )
    verb_match = re.match(verb_pattern, clause, flags=re.IGNORECASE)
    if verb_match:
        subj = verb_match.group(1).strip()
        verb = verb_match.group(2).strip()
        raw_val = verb_match.group(3).strip()
        attr, val = _infer_attribute_and_value(verb, raw_val)
        return ParsedMemory(
            subject=subj,
            attribute=attr,
            value=val,
            context=context,
            source=source,
            date=iso_date,
            depends_on=depends_on,
        )

    # Last-resort fallback so arbitrary natural language never fails
    words = clause.split()
    subject = words[0] if len(words) > 1 else "general"
    return ParsedMemory(
        subject=subject,
        attribute="note",
        value=clause,
        context=context,
        source=source,
        date=iso_date,
        depends_on=depends_on,
    )


def _get_api_key(explicit_api_key: str | None = None) -> str | None:
    if explicit_api_key and explicit_api_key.strip():
        return explicit_api_key.strip()
    for env_var in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        val = os.getenv(env_var)
        if val and val.strip():
            return val.strip()
    return None


def _is_non_retryable_api_error(exc: Exception) -> bool:
    code = getattr(exc, "code", None)
    return isinstance(code, int) and code in (400, 401, 403, 404)


class GeminiMemoryParser:
    """Parses free text into ParsedMemory via Gemini Flash with retries and rule fallback."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str = DEFAULT_FLASH_MODEL,
        max_attempts: int = 3,
        retry_backoff_seconds: float = 0.5,
        client: Any | None = None,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        self.model = model
        self.max_attempts = max_attempts
        self.retry_backoff_seconds = retry_backoff_seconds
        self._client = client
        self._api_key = _get_api_key(api_key)

    def _get_client(self) -> Any | None:
        if self._client is not None:
            return self._client
        if not self._api_key:
            return None
        self._client = genai.Client(api_key=self._api_key)
        return self._client

    def parse(
        self,
        text: str,
        *,
        default_context: str = DEFAULT_CONTEXT,
        default_source: str = DEFAULT_SOURCE,
        reference_date: str | dt.date | None = None,
    ) -> ParseOutcome:
        """Parse free text into a validated ParsedMemory, falling back to rules on any failure."""
        if not text or not text.strip():
            raise ValueError("Input text must not be empty")

        ref_date = _resolve_reference_date(reference_date).isoformat()
        client = self._get_client()
        if client is None:
            logger.info("No Gemini API key configured; using rule fallback parser.")
            memory = extract_with_rules(
                text,
                default_context=default_context,
                default_source=default_source,
                reference_date=ref_date,
            )
            return ParseOutcome(memory=memory, extractor="rule_fallback", attempts=0, error="No Gemini API key configured")

        base_prompt = (
            f"Reference date (use if text has no explicit date): {ref_date}\n"
            f"Default context (use if text has no explicit context): {default_context}\n"
            f"Default source (use if text has no explicit source): {default_source}\n"
            f"Text to parse:\n{text.strip()}"
        )
        prompt = base_prompt
        last_error: str | None = None
        attempts_made = 0

        for attempt in range(1, self.max_attempts + 1):
            attempts_made = attempt
            try:
                response = client.models.generate_content(
                    model=self.model,
                    contents=prompt,
                    config=genai_types.GenerateContentConfig(
                        system_instruction=_PARSER_SYSTEM_INSTRUCTION,
                        temperature=0.0,
                        response_mime_type="application/json",
                        response_schema=ParsedMemory,
                    ),
                )
                raw_text = getattr(response, "text", None)
                if not raw_text:
                    raise ValueError("Gemini returned an empty response body")

                payload = json.loads(_strip_json_fences(raw_text))
                if not isinstance(payload, dict):
                    raise ValueError(f"Expected JSON object, got {type(payload).__name__}")

                # Fill defaults only if Gemini omitted optional metadata keys
                payload.setdefault("context", default_context)
                payload.setdefault("source", default_source)
                payload.setdefault("date", ref_date)
                payload.setdefault("depends_on", [])

                memory = ParsedMemory.model_validate(payload)
                return ParseOutcome(memory=memory, extractor="gemini", attempts=attempt, error=None)

            except (json.JSONDecodeError, ValidationError, ValueError) as exc:
                last_error = f"Validation/JSON error on attempt {attempt}: {exc}"
                logger.warning(last_error)
                prompt = (
                    f"{base_prompt}\n\n"
                    f"Your previous JSON output failed validation with error: {exc}. "
                    "Return strictly valid JSON with keys: subject, attribute, value, context, source, date (YYYY-MM-DD), depends_on (list of strings)."
                )
            except genai_errors.APIError as exc:
                last_error = f"Gemini API error on attempt {attempt}: {exc}"
                logger.warning(last_error)
                if _is_non_retryable_api_error(exc):
                    break
                if attempt < self.max_attempts and self.retry_backoff_seconds > 0:
                    time.sleep(self.retry_backoff_seconds * attempt)
            except Exception as exc:  # noqa: BLE001 - guarantee fallback on unexpected SDK/network errors
                last_error = f"Unexpected LLM error on attempt {attempt}: {exc}"
                logger.warning(last_error)
                if attempt < self.max_attempts and self.retry_backoff_seconds > 0:
                    time.sleep(self.retry_backoff_seconds * attempt)

        logger.warning("Gemini parser failed (%s); falling back to rule extractor.", last_error)
        fallback_memory = extract_with_rules(
            text,
            default_context=default_context,
            default_source=default_source,
            reference_date=ref_date,
        )
        return ParseOutcome(
            memory=fallback_memory,
            extractor="rule_fallback",
            attempts=attempts_made,
            error=last_error,
        )


def parse_memory_text(
    text: str,
    *,
    default_context: str = DEFAULT_CONTEXT,
    default_source: str = DEFAULT_SOURCE,
    reference_date: str | dt.date | None = None,
    api_key: str | None = None,
    model: str = DEFAULT_FLASH_MODEL,
    max_attempts: int = 3,
    client: Any | None = None,
) -> ParsedMemory:
    """Convenience function returning a validated ParsedMemory directly."""
    parser = GeminiMemoryParser(
        api_key=api_key,
        model=model,
        max_attempts=max_attempts,
        client=client,
    )
    return parser.parse(
        text,
        default_context=default_context,
        default_source=default_source,
        reference_date=reference_date,
    ).memory
