"""Gemini LLM second-opinion advisor for ambiguous memory conflicts.

When the deterministic rule engine marks a conflict between an incoming memory
and existing memory record(s) as ambiguous, this module asks a Gemini Flash
model for `{action, reason}`. Any missing API key, API/network failure,
invalid JSON, unknown action, or empty reason is safely overridden by the
rule engine's fallback decision.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Sequence
from dataclasses import asdict, is_dataclass
from typing import Any, Literal, get_args

from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types
from pydantic import BaseModel, Field, ValidationError, field_validator

from llm_parser import (
    DEFAULT_FLASH_MODEL,
    _get_api_key,
    _is_non_retryable_api_error,
    _strip_json_fences,
)

logger = logging.getLogger(__name__)

ActionType = Literal["ADD", "REINFORCE", "REPLACE", "MODIFY", "COEXIST", "REJECT"]
VALID_ACTIONS: tuple[str, ...] = get_args(ActionType)

_ADVISOR_SYSTEM_INSTRUCTION = """You are the conflict-resolution second opinion for MemoryMesh, a temporal and context-aware AI memory system.
You are invoked ONLY when deterministic rules flag a conflict as ambiguous.

Choose exactly ONE action from:
- REPLACE: The incoming fact supersedes the existing fact for the same subject, attribute, and context (e.g., version upgrade, role change, location move).
- MODIFY: The incoming fact refines, scopes, or partially updates the existing fact without completely invalidating all of it.
- COEXIST: Both facts can remain valid simultaneously (e.g., different environments/contexts like production vs staging, dual values, or distinct valid perspectives).
- REJECT: The incoming fact is unreliable, stale/older than the existing fact, or contradicted by a higher-authority source.
- REINFORCE: The incoming fact confirms/corroborates the existing fact with equivalent meaning.
- ADD: The incoming fact is actually independent and does not conflict with the existing record.

Return ONLY valid JSON with keys:
- "action": one of ADD, REINFORCE, REPLACE, MODIFY, COEXIST, REJECT
- "reason": concise 1-2 sentence justification referencing context, dates, or source reliability.
"""


class ConflictOpinion(BaseModel):
    """Strict schema expected from Gemini for a conflict second opinion."""

    action: ActionType
    reason: str = Field(..., min_length=1)

    @field_validator("action", mode="before")
    @classmethod
    def _normalize_action(cls, v: Any) -> str:
        if not isinstance(v, str):
            raise ValueError(f"action must be a string, got {type(v).__name__}")
        normalized = v.strip().upper()
        if normalized not in VALID_ACTIONS:
            raise ValueError(f"action must be one of {VALID_ACTIONS}, got {v!r}")
        return normalized

    @field_validator("reason", mode="before")
    @classmethod
    def _validate_reason(cls, v: Any) -> str:
        if v is None:
            raise ValueError("reason must not be None")
        text = str(v).strip()
        if not text:
            raise ValueError("reason must not be empty")
        return text


class SecondOpinionResult(BaseModel):
    """Final conflict judgement, preserving rule fallback provenance."""

    action: ActionType
    reason: str
    decided_by: Literal["gemini", "rules_override"]
    rule_action: ActionType
    rule_reason: str
    attempts: int = 1
    error: str | None = None

    def to_decision_dict(self) -> dict[str, str]:
        """Return the minimal `{action, reason}` payload."""
        return {"action": self.action, "reason": self.reason}


def _memory_to_dict(memory: Any) -> dict[str, Any]:
    """Convert a Memory dataclass, Pydantic model, or dict into a JSON-safe dict."""
    if isinstance(memory, BaseModel):
        return memory.model_dump()
    if is_dataclass(memory) and not isinstance(memory, type):
        return asdict(memory)
    if isinstance(memory, dict):
        return dict(memory)

    fields = (
        "id",
        "subject",
        "attribute",
        "value",
        "context",
        "source",
        "confidence",
        "valid_from",
        "valid_to",
        "date",
        "status",
        "depends_on",
    )
    extracted: dict[str, Any] = {}
    for name in fields:
        if hasattr(memory, name):
            extracted[name] = getattr(memory, name)
    if not extracted:
        raise TypeError(f"Unsupported memory object type: {type(memory).__name__}")
    return extracted


def _normalize_existing(existing: Any) -> list[dict[str, Any]]:
    if isinstance(existing, Sequence) and not isinstance(existing, (str, bytes, dict)):
        items = [_memory_to_dict(item) for item in existing]
    else:
        items = [_memory_to_dict(existing)]
    if not items:
        raise ValueError("existing must contain at least one memory")
    return items


class ConflictAdvisor:
    """Requests a Gemini second opinion on ambiguous conflicts with rule override."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str = DEFAULT_FLASH_MODEL,
        max_attempts: int = 2,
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

    def _rule_override(
        self,
        rule_action: ActionType,
        rule_reason: str,
        *,
        attempts: int,
        error: str,
    ) -> SecondOpinionResult:
        return SecondOpinionResult(
            action=rule_action,
            reason=rule_reason,
            decided_by="rules_override",
            rule_action=rule_action,
            rule_reason=rule_reason,
            attempts=attempts,
            error=error,
        )

    def advise(
        self,
        incoming: Any,
        existing: Any,
        *,
        rule_action: ActionType = "COEXIST",
        rule_reason: str = "Ambiguous conflict; defaulted to rule engine judgement.",
    ) -> SecondOpinionResult:
        """Ask Gemini for `{action, reason}`, overriding with rules on any invalid/failed call."""
        normalized_rule_action = str(rule_action).strip().upper()
        if normalized_rule_action not in VALID_ACTIONS:
            raise ValueError(f"Invalid rule_action {rule_action!r}; expected one of {VALID_ACTIONS}")
        validated_rule_action: ActionType = normalized_rule_action  # type: ignore[assignment]
        clean_rule_reason = (rule_reason or "").strip() or "Rule engine fallback decision."

        incoming_dict = _memory_to_dict(incoming)
        existing_list = _normalize_existing(existing)

        client = self._get_client()
        if client is None:
            logger.info("No Gemini API key configured; keeping rule decision (%s).", validated_rule_action)
            return self._rule_override(
                validated_rule_action,
                clean_rule_reason,
                attempts=0,
                error="No Gemini API key configured",
            )

        base_prompt = (
            "Incoming memory candidate:\n"
            f"{json.dumps(incoming_dict, default=str, indent=2)}\n\n"
            "Existing memory record(s):\n"
            f"{json.dumps(existing_list, default=str, indent=2)}\n\n"
            f"Rule engine preliminary assessment: {validated_rule_action} ({clean_rule_reason})\n"
            "Provide your second opinion as JSON with keys `action` and `reason`."
        )
        prompt = base_prompt
        last_error = "Unknown error"
        attempts_made = 0

        for attempt in range(1, self.max_attempts + 1):
            attempts_made = attempt
            try:
                response = client.models.generate_content(
                    model=self.model,
                    contents=prompt,
                    config=genai_types.GenerateContentConfig(
                        system_instruction=_ADVISOR_SYSTEM_INSTRUCTION,
                        temperature=0.0,
                        response_mime_type="application/json",
                        response_schema=ConflictOpinion,
                    ),
                )
                raw_text = getattr(response, "text", None)
                if not raw_text:
                    raise ValueError("Gemini returned an empty response body")

                payload = json.loads(_strip_json_fences(raw_text))
                if not isinstance(payload, dict):
                    raise ValueError(f"Expected JSON object, got {type(payload).__name__}")

                opinion = ConflictOpinion.model_validate(payload)
                return SecondOpinionResult(
                    action=opinion.action,
                    reason=opinion.reason,
                    decided_by="gemini",
                    rule_action=validated_rule_action,
                    rule_reason=clean_rule_reason,
                    attempts=attempt,
                    error=None,
                )
            except (json.JSONDecodeError, ValidationError, ValueError) as exc:
                last_error = f"Invalid LLM second-opinion output on attempt {attempt}: {exc}"
                logger.warning(last_error)
                prompt = (
                    f"{base_prompt}\n\n"
                    f"Your previous output was invalid ({exc}). "
                    f"Return strictly valid JSON with `action` in {list(VALID_ACTIONS)} and a non-empty `reason`."
                )
            except genai_errors.APIError as exc:
                last_error = f"Gemini API error on attempt {attempt}: {exc}"
                logger.warning(last_error)
                if _is_non_retryable_api_error(exc):
                    break
                if attempt < self.max_attempts and self.retry_backoff_seconds > 0:
                    time.sleep(self.retry_backoff_seconds * attempt)
            except Exception as exc:  # noqa: BLE001 - guarantee rule override on unexpected errors
                last_error = f"Unexpected LLM error on attempt {attempt}: {exc}"
                logger.warning(last_error)
                if attempt < self.max_attempts and self.retry_backoff_seconds > 0:
                    time.sleep(self.retry_backoff_seconds * attempt)

        logger.warning(
            "Conflict second opinion overridden by rules (%s): %s",
            validated_rule_action,
            last_error,
        )
        return self._rule_override(
            validated_rule_action,
            clean_rule_reason,
            attempts=attempts_made,
            error=last_error,
        )


def get_conflict_second_opinion(
    incoming: Any,
    existing: Any,
    *,
    rule_action: ActionType = "COEXIST",
    rule_reason: str = "Ambiguous conflict; defaulted to rule engine judgement.",
    api_key: str | None = None,
    model: str = DEFAULT_FLASH_MODEL,
    max_attempts: int = 2,
    client: Any | None = None,
) -> SecondOpinionResult:
    """Convenience wrapper around ConflictAdvisor.advise()."""
    advisor = ConflictAdvisor(
        api_key=api_key,
        model=model,
        max_attempts=max_attempts,
        client=client,
    )
    return advisor.advise(
        incoming,
        existing,
        rule_action=rule_action,
        rule_reason=rule_reason,
    )
