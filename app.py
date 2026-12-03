"""FastAPI backend for MemoryMesh with SQLite persistence, Gemini parsing, and time-travel retrieval."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from conflict_advisor import ConflictAdvisor
from conflict_classifier import LocalConflictClassifier
from db import DEFAULT_DB_PATH, SQLiteMemoryStore
from engine import MemoryMesh
from eval.evaluate import run_evaluation
from llm_parser import GeminiMemoryParser
from nl_extractor_model import LocalMemoryExtractor
from seed_demo import seed_mesh
from torch_conflict_net import TorchConflictResolver
from torch_nl_net import TorchNLExtractor

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass


class MemoryInput(BaseModel):
    """Request body for POST /memory supporting plain text or pre-structured fields."""

    text: str | None = Field(default=None, description="Plain-English memory statement")
    subject: str | None = None
    attribute: str | None = None
    value: str | None = None
    context: str | None = None
    source: str | None = None
    date: str | None = None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    depends_on: list[str] = Field(default_factory=list)
    action_hint: str | None = None
    use_llm: bool = False


def create_app(
    *,
    db_path: str | Path = DEFAULT_DB_PATH,
    parser: GeminiMemoryParser | None = None,
    advisor: ConflictAdvisor | None = None,
    ml_classifier: LocalConflictClassifier | None = None,
    nl_extractor: LocalMemoryExtractor | None = None,
    torch_conflict: TorchConflictResolver | None = None,
    torch_nl: TorchNLExtractor | None = None,
) -> FastAPI:
    """Create a configured FastAPI application instance."""
    app = FastAPI(
        title="MemoryMesh API",
        description="Conflict-aware, temporally valid, provenance-tracked AI memory graph.",
        version="1.0.0",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    store = SQLiteMemoryStore(db_path=db_path)
    mesh: MemoryMesh = store.load_mesh()
    llm_parser = parser or GeminiMemoryParser()
    llm_advisor = advisor or ConflictAdvisor()
    local_ml = ml_classifier or LocalConflictClassifier()
    local_nl = nl_extractor or LocalMemoryExtractor()
    deep_conflict = torch_conflict or TorchConflictResolver()
    deep_nl = torch_nl or TorchNLExtractor()

    app.state.store = store
    app.state.mesh = mesh
    app.state.ml_classifier = local_ml
    app.state.nl_extractor = local_nl
    app.state.torch_conflict = deep_conflict
    app.state.torch_nl = deep_nl

    def _make_second_opinion_hook(*, allow_llm: bool) -> Any:
        def _hook(
            incoming: dict[str, Any],
            existing: list[dict[str, Any]],
            rule_action: str,
            rule_reason: str,
        ) -> tuple[str, str, str]:
            deep_pred = deep_conflict.predict(incoming, existing[-1]) if existing else None
            ml_pred = local_ml.predict(incoming, existing[-1]) if existing else None
            ml_fallback_action = rule_action
            ml_fallback_reason = rule_reason
            ml_decider = "rules_override"
            if deep_pred and deep_pred["probability"] >= 0.60:
                ml_fallback_action = deep_pred["action"]
                ml_fallback_reason = deep_pred["reason"]
                ml_decider = "pytorch_net"
            elif ml_pred and ml_pred["probability"] >= 0.65:
                ml_fallback_action = ml_pred["action"]
                ml_fallback_reason = ml_pred["reason"]
                ml_decider = "local_ml"

            if allow_llm:
                result = llm_advisor.advise(
                    incoming,
                    existing,
                    rule_action=ml_fallback_action,  # type: ignore[arg-type]
                    rule_reason=ml_fallback_reason,
                )
                if result.decided_by == "gemini":
                    return result.action, result.reason, "gemini"
            return ml_fallback_action, ml_fallback_reason, ml_decider

        return _hook

    @app.get("/")
    def root() -> dict[str, Any]:
        current_mesh: MemoryMesh = app.state.mesh
        return {
            "service": "MemoryMesh API",
            "status": "ok",
            "docs": "/docs",
            "health": "/health",
            "ui": "http://localhost:5173",
            "endpoints": [
                "POST /memory",
                "GET /graph",
                "GET /as_of?date=YYYY-MM-DD",
                "GET /retrieve?query=...",
                "GET /decisions",
                "GET /memory/{memory_id}/provenance",
                "POST /seed",
                "POST /reset",
            ],
            "memories": len(current_mesh.memories),
            "decisions": len(current_mesh.decisions),
        }

    @app.get("/health")
    def health() -> dict[str, Any]:
        current_mesh: MemoryMesh = app.state.mesh
        return {
            "status": "ok",
            "memories": len(current_mesh.memories),
            "edges": len(current_mesh.edges),
            "decisions": len(current_mesh.decisions),
        }

    @app.post("/memory")
    def add_memory(payload: MemoryInput) -> dict[str, Any]:
        current_mesh: MemoryMesh = app.state.mesh
        default_ctx = (payload.context or "global").strip() or "global"
        default_src = (payload.source or "user").strip() or "user"

        if payload.text and payload.text.strip():
            if payload.use_llm:
                outcome = llm_parser.parse(
                    payload.text,
                    default_context=default_ctx,
                    default_source=default_src,
                    reference_date=payload.date,
                )
                if outcome.extractor == "gemini":
                    parsed_mem = outcome.memory
                    extractor = "gemini"
                else:
                    parsed_mem, _ = deep_nl.parse(
                        payload.text,
                        default_context=default_ctx,
                        default_source=default_src,
                        reference_date=payload.date,
                    )
                    extractor = "pytorch_nl_net"
            else:
                parsed_mem, _ = deep_nl.parse(
                    payload.text,
                    default_context=default_ctx,
                    default_source=default_src,
                    reference_date=payload.date,
                )
                extractor = "pytorch_nl_net"

            subject = payload.subject or parsed_mem.subject
            attribute = payload.attribute or parsed_mem.attribute
            value = payload.value or parsed_mem.value
            context = payload.context or parsed_mem.context
            source = payload.source or parsed_mem.source
            eff_date = payload.date or parsed_mem.date
            depends_on = payload.depends_on or parsed_mem.depends_on
            parsed_dict = parsed_mem.model_dump()
            input_text = payload.text.strip()
        elif payload.subject and payload.attribute and payload.value:
            subject = payload.subject
            attribute = payload.attribute
            value = payload.value
            context = default_ctx
            source = default_src
            eff_date = payload.date
            depends_on = payload.depends_on
            extractor = "structured"
            parsed_dict = {
                "subject": subject,
                "attribute": attribute,
                "value": value,
                "context": context,
                "source": source,
                "date": eff_date,
                "depends_on": list(depends_on),
            }
            input_text = f"{subject} {attribute} = {value}"
        else:
            raise HTTPException(
                status_code=422,
                detail="Provide either non-empty 'text' or structured 'subject', 'attribute', and 'value'.",
            )

        try:
            decision = current_mesh.add(
                subject=subject,
                attribute=attribute,
                value=value,
                source=source,
                context=context,
                confidence=payload.confidence,
                valid_from=eff_date,
                depends_on=depends_on,
                action_hint=payload.action_hint,
                second_opinion_hook=_make_second_opinion_hook(allow_llm=payload.use_llm),
                input_text=input_text,
                parsed=parsed_dict,
                extractor=extractor,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        store.save_mesh(current_mesh)
        out = decision.to_dict()
        out["parsed"] = parsed_dict
        out["extractor"] = extractor
        out["input_text"] = input_text
        return out

    @app.get("/graph")
    def get_graph(
        as_of: str | None = Query(default=None, description="Optional YYYY-MM-DD snapshot date"),
        date: str | None = Query(default=None, description="Alias for as_of"),
        layer: str | None = Query(default=None, description="Optional layer filter: L1_cloud .. L16_policy"),
    ) -> dict[str, Any]:
        current_mesh: MemoryMesh = app.state.mesh
        target = as_of or date
        try:
            return current_mesh.graph(as_of=target, layer=layer)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=f"Invalid date: {exc}") from exc

    @app.get("/as_of")
    def get_as_of(
        date: str = Query(..., description="ISO date YYYY-MM-DD"),
        subject: str | None = Query(default=None),
        context: str | None = Query(default=None),
        include_rejected: bool = Query(default=False),
    ) -> dict[str, Any]:
        current_mesh: MemoryMesh = app.state.mesh
        try:
            memories = current_mesh.as_of(
                date,
                subject=subject,
                context=context,
                include_rejected=include_rejected,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=f"Invalid date: {exc}") from exc
        return {
            "date": date,
            "count": len(memories),
            "memories": [m.to_dict() for m in memories],
        }

    @app.get("/retrieve")
    def retrieve_memories(
        query: str = Query(..., min_length=1),
        context: str | None = Query(default=None),
        date: str | None = Query(default=None),
        limit: int = Query(default=10, ge=1, le=50),
    ) -> dict[str, Any]:
        current_mesh: MemoryMesh = app.state.mesh
        try:
            hits = current_mesh.retrieve(query, context=context, date=date, limit=limit)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {
            "query": query,
            "context": context,
            "date": date,
            "count": len(hits),
            "results": hits,
        }

    @app.get("/decisions")
    def get_decisions(order: str = Query(default="desc", pattern="^(asc|desc)$")) -> dict[str, Any]:
        current_mesh: MemoryMesh = app.state.mesh
        items = list(current_mesh.decisions)
        if order == "desc":
            items.reverse()
        return {
            "count": len(items),
            "decisions": items,
        }

    @app.get("/memory/{memory_id}/provenance")
    def get_memory_provenance(memory_id: str) -> dict[str, Any]:
        current_mesh: MemoryMesh = app.state.mesh
        if memory_id not in current_mesh.memories:
            raise HTTPException(status_code=404, detail=f"Memory '{memory_id}' not found")
        mem = current_mesh.memories[memory_id]
        return {
            "memory_id": memory_id,
            "memory": mem.to_dict(),
            "provenance": list(mem.provenance),
        }

    @app.post("/seed")
    def seed_demo_data() -> dict[str, Any]:
        fresh = MemoryMesh()
        _, results = seed_mesh(
            fresh,
            second_opinion_hook=_make_second_opinion_hook(allow_llm=False),
            nl_parser_fn=deep_nl.parse,
        )
        app.state.mesh = fresh
        store.save_mesh(fresh)
        return {
            "seeded": len(results),
            "decisions": results,
            "graph": fresh.graph(),
        }

    @app.post("/reset")
    def reset_data() -> dict[str, Any]:
        fresh = store.clear()
        app.state.mesh = fresh
        return {"status": "reset", "graph": fresh.graph()}

    @app.get("/evaluate")
    def evaluate_benchmark() -> dict[str, Any]:
        return run_evaluation()

    @app.get("/model-info")
    def model_info() -> dict[str, Any]:
        total_deep_params = int(deep_conflict.metadata.get("trainable_parameters", 0)) + int(
            deep_nl.metadata.get("trainable_parameters", 0)
        )
        total_deep_layers = int(deep_conflict.metadata.get("num_layers", 0)) + int(
            deep_nl.metadata.get("num_layers", 0)
        )
        combined_comparison = list(local_ml.metadata.get("model_comparison", [])) + [
            {
                "model": f"PyTorch MemoryConflictNet ({deep_conflict.metadata.get('trainable_parameters', 0):,} params, {deep_conflict.metadata.get('num_layers', 0)} layers)",
                "train_accuracy": deep_conflict.metadata.get("train_accuracy"),
                "test_accuracy": deep_conflict.metadata.get("test_accuracy"),
                "test_macro_f1": deep_conflict.metadata.get("test_macro_f1"),
            }
        ]
        return {
            "mode": "self_trained_deep_learning",
            "architecture": "PyTorch Multi-Layer Deep Neural Stack (MemoryNLNet + MemoryConflictNet) + Temporal Graph Rules",
            "total_neural_parameters": total_deep_params,
            "total_neural_layers": total_deep_layers,
            "torch_conflict_model": deep_conflict.metadata,
            "torch_nl_model": deep_nl.metadata,
            "local_nl_model": local_nl.metadata,
            "local_ml_model": {**local_ml.metadata, "model_comparison": combined_comparison},
            "llm_parser_model": llm_parser.model,
            "llm_advisor_model": llm_advisor.model,
        }

    @app.get("/context-pack")
    def get_context_pack(
        query: str = Query(..., min_length=1),
        context: str | None = Query(default=None),
        date: str | None = Query(default=None),
        limit: int = Query(default=5, ge=1, le=20),
    ) -> dict[str, Any]:
        current_mesh: MemoryMesh = app.state.mesh
        try:
            return current_mesh.build_context_pack(query, context=context, date=date, limit=limit)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    return app


app = create_app()
