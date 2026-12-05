# MemoryMesh (SNH-AI-03) — Deep Neural & 16-Layer Branch (`custom-model`)

> **Branch Comparison:**
> - `custom-model` (this branch): **7.53M-Parameter Self-Trained PyTorch Deep Neural Stack (79 layers) + 16-Layer Enterprise Memory Graph (44 nodes)** — runs with **zero external API keys** using:
>   1. `MemoryNLNet` (`torch_nl_net.py`): **3,922,357 params, 39 layers** (Embedding → Multi-Scale Conv1d → 4-Head Self-Attention → AttentionPool → 16 Residual Blocks → 3 Multi-Task Heads: Attribute `96.2%`, Context `86.5%`, Intent `98.1%`).
>   2. `MemoryConflictNet` (`torch_conflict_net.py`): **3,611,314 params, 40 layers** (Wide & Deep Siamese Multi-Scale Conv1d + Self-Attention → Interaction Layer → Tabular Branch + Direct Residual Path → 16 Residual Highway Blocks → Dual Action/Certainty Heads, `100%` test accuracy on 540 pairs, `80.0%` on unseen OOD pairs).
>   3. **16-Layer Enterprise Graph** (`L1 Cloud` → `L2 Network` → `L3 Compute` → ... → `L16 Governance`) with 45 scenarios (44 nodes, 59+ edges) and multi-hop transitive `stale_risk` cascades across all 16 tiers.
> - `main`: **Gemini Flash API Edition** — uses Gemini Flash API (`GEMINI_API_KEY` in `.env`) as primary parser and conflict second-opinion, with local ML & rules as fallbacks.

**Conflict-Aware, Temporally Valid, Provenance-Tracked Long-Term AI Memory**

Conventional AI memory systems follow `Store -> Retrieve -> Generate`, blindly appending conflicting facts and letting the LLM guess between outdated, contradictory, or context-mismatched statements. **MemoryMesh** replaces append-only memory with a **conflict-aware temporal knowledge graph** that classifies every incoming fact as `ADD`, `REINFORCE`, `REPLACE`, `MODIFY`, `COEXIST`, or `REJECT`, tracks full provenance, cascades `stale_risk` across dependencies, and supports time-travel (`as_of`) and context-aware ranked retrieval.

---

## Architecture

```mermaid
flowchart LR
    U["Plain-English Input"] --> NL["MemoryNLNet<br/>(PyTorch 3.92M params, 39 layers)"]
    U -.->|Optional API Mode| P["Gemini Flash Parser<br/>(Strict JSON + Retry)"]
    NL --> E["MemoryMesh Core Engine<br/>(Tier 1: Temporal & Authority Rules)"]
    P --> E
    E <-->|Ambiguous Conflict| CN["MemoryConflictNet<br/>(PyTorch Wide & Deep 3.61M params, 40 layers)"]
    CN -.->|Fallback| ML["scikit-learn Baseline<br/>(LogReg / RF / MLP)"]
    E --> C["16-Layer Dependency Cascade<br/>(stale_risk propagation L1..L16)"]
    E --> DB["SQLite Store<br/>(memories, edges, decisions, provenance)"]
    DB --> API["FastAPI Backend<br/>(/memory, /graph, /as_of, /retrieve, /context-pack, /evaluate, /model-info)"]
    API --> UI["React + React Flow UI<br/>(4x4 16-Layer Matrix, Timeline Replay, Agent Context, Benchmark)"]
```

---

## Key Capabilities

- **6 Conflict Resolution Decisions**:
  - `ADD`: Brand-new `(subject, attribute)` fact.
  - `REINFORCE`: Corroborates an active fact in the same context, boosting confidence & appending provenance **without consuming a new memory ID**.
  - `REPLACE`: Supersedes an older conflicting fact in the same context (`old.status = "historical"`, `old.valid_to = new.valid_from`).
  - `MODIFY`: Refines or narrows an existing fact while preserving lineage.
  - `COEXIST`: Keeps distinct contexts (e.g., `production` vs `staging`) valid simultaneously.
  - `REJECT`: Blocks out-of-order stale claims or low-confidence rumors (`status = "rejected"`).
- **Transitive Dependency Cascade (`stale_risk`)**: Updating or modifying an upstream memory automatically flags downstream `DEPENDS_ON` memories with `stale_risk = True`.
- **Temporal Reasoning (`as_of`)**: Reconstruct exact truth and graph states at any historical date (`YYYY-MM-DD`).
- **Context-Aware Ranked Retrieval (`retrieve`)**: Ranks memories by lexical relevance, context match (`exact > global > mismatch`), confidence, recency, and stale-risk penalty.
- **3-Tier Hybrid AI Architecture (Rules + Trained Local ML + Gemini Flash)**:
  - *Tier 1*: Fast deterministic temporal, context, and authority rules (`engine.py`).
  - *Tier 2*: Locally trained `scikit-learn` (`StandardScaler + LogisticRegression`) conflict classifier (`conflict_classifier.py`) using 14 engineered temporal, confidence, context, and character TF-IDF / sequence-similarity features (270 labeled conflict pairs, 80/20 split).
  - *Tier 3*: Gemini Flash strict JSON parser & LLM second opinion (`llm_parser.py`, `conflict_advisor.py`) with automatic fallback to Tiers 1–2 if offline or invalid.
- **Grounded Agent Context Pack (`/context-pack`)**: Emits an LLM-ready prompt context block with provenance citations, `stale_risk` warnings, and explicitly excluded historical/rejected claims.
- **SQLite Persistence & Audit Log**: Survives restarts (`memorymesh.db`) with per-memory provenance history.

---

## Evaluation (50 Conflicting-Fact Test Cases + OOD Benchmark)

Comparison between a naive append-only keyword baseline, a `TfidfVectorizer` cosine-similarity RAG baseline, and `MemoryMesh` (`python eval/evaluate.py`):

| Category | Cases | Naive Keyword | TF-IDF Cosine RAG | MemoryMesh |
|---|---:|---:|---:|---:|
| Current Truth (Replace) | 6 | 6/6 (100.0%) | 6/6 (100.0%) | 6/6 (100.0%) |
| Time-Travel (as_of X) | 6 | 0/6 (0.0%) | 0/6 (0.0%) | 6/6 (100.0%) |
| Context Isolation (Coexist) | 6 | 0/6 (0.0%) | 0/6 (0.0%) | 6/6 (100.0%) |
| Conflict Rejection (Reject) | 6 | 0/6 (0.0%) | 0/6 (0.0%) | 6/6 (100.0%) |
| Modify & Cascade (Stale Risk) | 6 | 0/6 (0.0%) | 0/6 (0.0%) | 6/6 (100.0%) |
| End-to-End Raw English | 10 | 5/10 (50.0%) | 4/10 (40.0%) | 10/10 (100.0%) |
| Adversarial & Multi-Hop | 10 | 1/10 (10.0%) | 1/10 (10.0%) | 10/10 (100.0%) |
| **Overall Total** | **50** | **12/50 (24.0%)** | **11/50 (22.0%)** | **50/50 (100.0%)** |

- **Out-of-Distribution (OOD) Hard Conflict Benchmark** (`MemoryConflictNet` on 20 unseen hand-written pairs): **16/20 (`80.0%`, macro F1 `0.7899`)**.

---

## Project Structure

- `engine.py` — Pure Python stdlib core (`Memory`, `MemoryMesh`, 16-layer graph ontology, conflict rules, multi-hop cascade, `as_of`, `retrieve`, `build_context_pack`, `graph`)
- `torch_conflict_net.py` — PyTorch Wide & Deep Siamese Multi-Scale Conv + Self-Attention + 16-Residual-Block network (`models/conflict_net.pt`, 3.61M params, 40 layers)
- `torch_nl_net.py` — PyTorch Multi-Task Conv + Self-Attention + 16-Residual-Block NL parser (`models/nl_net.pt`, 3.92M params, 39 layers)
- `conflict_classifier.py` & `nl_extractor_model.py` — scikit-learn TF-IDF / LogReg / RandomForest / MLP baselines (`models/*.joblib`)
- `llm_parser.py` — Gemini Flash strict JSON parser with retry + regex/rule fallback
- `conflict_advisor.py` — Gemini Flash ambiguous-conflict second opinion with rule override
- `db.py` — SQLite persistence (`SQLiteMemoryStore`)
- `app.py` — FastAPI REST API (`POST /memory`, `GET /graph`, `GET /as_of`, `GET /retrieve`, `GET /context-pack`, `GET /decisions`, `GET /evaluate`, `GET /model-info`, `POST /seed`, `POST /reset`)
- `seed_demo.py` & `demo.py` — Deterministic scripted scenarios (`Replace`, `Coexist`, `Reject`, `Modify`, `Cascade`, `Reinforce`)
- `frontend/` — React + Vite + React Flow visualization UI
- `eval/evaluate.py` — 50-case benchmark (Naive Keyword vs TF-IDF Cosine RAG vs MemoryMesh + OOD PyTorch eval)
- `tests/` — Unit and API tests (`pytest`)
- `start.ps1` / `start.sh` — One-command backend + frontend launchers
- `DEMO_SCRIPT.md` & `SUBMISSION_WRITEUP.md` — 2:30 demo script & hackathon write-up
- `LICENSE` — MIT License

---

## Quickstart

### One-Command Launch (Recommended)
- **Windows PowerShell:**
  ```powershell
  pip install -r requirements.txt
  .\start.ps1
  ```
- **macOS / Linux:**
  ```bash
  pip install -r requirements.txt
  chmod +x start.sh && ./start.sh
  ```
Open `http://localhost:5173` and click **Load Demo Scenarios** to explore the 16-layer graph, Timeline Replay, Grounded Context Pack, and 50-case Benchmark.

### Manual Setup (Backend & Tests)
```powershell
pip install -r requirements.txt
python -m pytest -v tests/
python demo.py
python eval/evaluate.py
```

Run the FastAPI server (optional: set `GEMINI_API_KEY` for live Gemini Flash parsing):
```powershell
python -m uvicorn app:app --reload --port 8000
```

### 2. Frontend UI
```powershell
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173` and click **Load Demo Scenarios** to explore the live graph and time-travel slider.
