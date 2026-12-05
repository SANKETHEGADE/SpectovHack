# MemoryMesh (SNH-AI-03) — Spectov Hackathon Submission Write-Up

## Problem Statement
AI agents accumulate memories about users, infrastructure, services, and policies over time—but conventional `Store -> Retrieve -> Generate` pipelines simply append every statement. When facts become outdated, contradictory, duplicated, context-dependent, or unreliable (e.g., `"Server A uses Python 3.10"` followed later by `"Server A migrated to Python 3.12"`), vector stores retrieve conflicting chunks simultaneously and leave the LLM guessing.

## Solution: MemoryMesh
**MemoryMesh** is a conflict-aware, temporally valid, provenance-tracked long-term AI memory graph that classifies every incoming statement into one of six explicit lifecycle actions:
- **`ADD`** — Creates a new active memory node.
- **`REINFORCE`** — Corroborates an equivalent active memory (including paraphrase equivalence like `Postgres 16` ↔ `PostgreSQL 16`), boosting confidence and appending provenance **without consuming a new memory ID**.
- **`REPLACE`** — Transitions superseded facts to `historical` (`valid_to = new.valid_from`) instead of deleting them, enabling exact time-travel queries (`as_of(date)`).
- **`MODIFY`** — Refines or scopes an existing fact while preserving lineage.
- **`COEXIST`** — Keeps conflicting values simultaneously valid across distinct contexts (e.g., `production` vs `staging` or `eu_prod`).
- **`REJECT`** — Blocks out-of-order stale claims and low-confidence rumors (`status = "rejected"`), keeping them visible in the audit graph without polluting retrieval.

Updating or modifying any upstream memory automatically triggers **transitive `DEPENDS_ON` cascades**, flagging affected downstream memories across a **16-layer enterprise ontology** (`L1 Cloud` → `L16 Governance`) with `stale_risk = True`.

## AI Engineering Architecture (`custom-model` Branch)
1. **Self-Trained PyTorch Deep Neural Stack (7,533,671 trainable parameters · 79 neural layers, zero external API keys required):**
   - **`MemoryNLNet` (`torch_nl_net.py`)** — **3,922,357 params · 39 layers**: Hashed subword+word embedding → Multi-Scale Conv1d → 4-Head Self-Attention → Attention Pooling → 16 Residual Blocks → 3 Multi-Task Heads (`attribute` 96.2%, `context` 86.5%, `intent` 98.1%).
   - **`MemoryConflictNet` (`torch_conflict_net.py`)** — **3,611,314 params · 40 layers**: Wide & Deep Siamese Multi-Scale Conv1d + Self-Attention → Cross-Interaction Layer → 16 Residual Highway Blocks + Direct Tabular Residual Path → Dual Action & Certainty Heads (`100.0%` in-distribution test accuracy on 540 pairs, `80.0%` on 20 unseen Out-of-Distribution pairs).
2. **Optional Gemini Flash Tier (`main` Branch / Escalation):** Strict JSON extraction (`llm_parser.py`) + ambiguous-conflict second opinion (`conflict_advisor.py`) with automatic fallback to local PyTorch models and deterministic rules.
3. **Grounded RAG Context Pack (`GET /context-pack`):** Delivers LLM-ready prompt blocks ranked by relevance + context match + confidence + recency, with provenance citations, `STALE_RISK` alerts, and explicitly excluded historical/rejected claims.

## Benchmark Results (50 Conflicting-Fact Test Cases)
| Category | Cases | Naive Keyword | TF-IDF Cosine RAG | MemoryMesh |
|---|---:|---:|---:|---:|
| Current Truth (Replace) | 6 | 6/6 (100.0%) | 6/6 (100.0%) | 6/6 (100.0%) |
| Time-Travel (`as_of X`) | 6 | 0/6 (0.0%) | 0/6 (0.0%) | 6/6 (100.0%) |
| Context Isolation (Coexist) | 6 | 0/6 (0.0%) | 0/6 (0.0%) | 6/6 (100.0%) |
| Conflict Rejection (Reject) | 6 | 0/6 (0.0%) | 0/6 (0.0%) | 6/6 (100.0%) |
| Modify & Cascade (Stale Risk) | 6 | 0/6 (0.0%) | 0/6 (0.0%) | 6/6 (100.0%) |
| End-to-End Raw English | 10 | 5/10 (50.0%) | 4/10 (40.0%) | 10/10 (100.0%) |
| Adversarial & Multi-Hop | 10 | 1/10 (10.0%) | 1/10 (10.0%) | 10/10 (100.0%) |
| **Overall Total** | **50** | **12/50 (24.0%)** | **11/50 (22.0%)** | **50/50 (100.0%)** |

## Stack
- **Backend:** Python, FastAPI, SQLite, PyTorch, scikit-learn, Google GenAI SDK (optional escalation)
- **Frontend:** React 18, Vite, React Flow (`@xyflow/react`) with 4×4 16-layer matrix, Timeline Replay, Provenance Inspector, Grounded Context Pack viewer, and Live Benchmark tab.
- **Repository:** https://github.com/SANKETHEGADE/SpectovHack (branch `custom-model` for self-trained PyTorch stack, branch `main` for Gemini Flash API edition)
