# MemoryMesh — 2:30 Demo Script

## 0:00 – 0:25 | The Problem
- "Conventional AI memory is just Store -> Retrieve -> Generate. When facts evolve—like a server upgrading from Python 3.10 to 3.12—vector stores return BOTH versions and let the LLM hallucinate."
- "MemoryMesh turns memory into a conflict-aware temporal knowledge graph that decides whether new information should ADD, REINFORCE, REPLACE, MODIFY, COEXIST, or REJECT."

## 0:25 – 1:15 | Live Demo: Seeded Conflict Scenarios
1. Open the UI (`http://localhost:5173`) and click **Load Demo Scenarios** (deterministic, zero network risk).
2. Point out the color-coded React Flow graph:
   - **Green**: Current active truths (`Server A = 3.12` in production, `3.13` in staging, `Payment Gateway = PostgreSQL 16 (Multi-AZ HA)`).
   - **Grey**: Superseded historical truths (`Server A = 3.10`, `PostgreSQL 16`) preserved with `valid_from` / `valid_to`.
   - **Red**: Rejected low-confidence rumor (`Server A = 2.7` from `rumor`).
   - **Amber**: Downstream dependencies flagged `stale_risk` (`Auth Service` and transitive `Billing Worker`) via `DEPENDS_ON` cascade when `Server A` migrated.
3. Click node `m1` (`Server A = 3.10`) to show the **Provenance Timeline**: `created` -> `reinforced` (without consuming a new ID) -> `superseded`.

## 1:15 – 1:50 | Time-Travel & Context-Aware Retrieval
1. Drag the **Time Travel** slider back to `2026-03-10`:
   - `Server A = 3.10` turns **Green** again; `Auth Service` and `Billing Worker` are healthy **Green** (not stale yet).
2. Drag forward to `2026-09-01`:
   - `Server A = 3.10` flips **Grey**, `3.12` turns **Green**, and `Auth Service` + `Billing Worker` flip **Amber** (`STALE RISK`).
3. Switch to **Context Retrieval** tab and query `"Server A python version"`:
   - Under `production`, `3.12` ranks #1.
   - Under `staging`, `3.13` ranks #1 (`COEXIST`).

## 1:50 – 2:30 | Natural Language Ingestion + Benchmark
1. In **Add Memory**, type a plain-English statement (parsed by Gemini Flash with strict JSON + regex fallback):
   `"Auth Service upgraded to FastAPI 0.115 in production on 2026-10-01, reported by devops"`
   - Show the **Decision Card** (`REPLACE`, confidence, source, reason).
2. Briefly show our **30-case evaluation table**: Naive append-only baseline vs MemoryMesh across Current Truth, Time-Travel `as_of`, Context Isolation, Rejection, and Cascade `stale_risk`.
