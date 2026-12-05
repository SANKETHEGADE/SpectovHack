# MemoryMesh — 2:30 Demo Video Script (Spectov SNH-AI-03)

> **Pre-recording setup (two terminals, zero external API keys needed on `custom-model`):**
> - Terminal 1: `cd D:\Spectov; python -m uvicorn app:app --reload --port 8000`
> - Terminal 2: `cd D:\Spectov\frontend; npm run dev`
> - Open `http://localhost:5173` at 1080p full-screen, click **Reset** before hitting Record.

---

## 0:00 – 0:25 | The Problem & Hook
- *(Show empty graph or terminal slide)*
- **Say:** "Conventional AI memory is just `Store -> Retrieve -> Generate`. When facts change—like `Server A` upgrading from Python `3.10` to `3.12`—vector stores return BOTH versions and let the LLM hallucinate."
- **Say:** "MemoryMesh turns agent memory into a **conflict-aware, 16-layer temporal knowledge graph** backed by **7.53M parameters of self-trained PyTorch networks** that decides whether incoming information should `ADD`, `REINFORCE`, `REPLACE`, `MODIFY`, `COEXIST`, or `REJECT`."

---

## 0:25 – 1:15 | Live 16-Layer Graph + PyTorch Conflict Resolution
1. Click **Load Demo Scenarios** (`POST /seed` loads 45 scenarios into 44 nodes across 16 architectural layers `L1 Cloud` → `L16 Governance` in a 4×4 matrix).
2. Point out the color legend and **Filter Bar**:
   - **Green** = Current active truths (`Server A = 3.12` prod, `3.13` staging `COEXIST`, `Payment Gateway DB = PostgreSQL 16 (Multi-AZ HA)` `MODIFY`).
   - **Grey** = Historical truths (`Server A = 3.10`, `Alice = Senior Engineer`) preserved with `valid_from` / `valid_to`.
   - **Red** = Rejected low-trust claims (`Server A = 2.7` rumor, `Secrets Vault = TLS 1.0`).
   - **Amber** = Downstream dependencies flagged `STALE RISK` across layers when upstream `Server A` or `Payment Gateway DB` changed.
3. Click **`m7`** (`Server A = 3.10`, Grey) to show:
   - Highlighted connected edges (`REINFORCE`, `COEXIST`, `REJECT`, `REPLACE`, `DEPENDS_ON`).
   - **Provenance History** drawer: `created` → `reinforced` (without consuming a new memory ID) → `superseded`.
4. Point to the **Decisions** sidebar and click the **`REPLACE`** or scroll to the **`PyTorch`** badge cards (`Notification Service` / `Rate Limit Cache`), showing `MemoryConflictNet` (`pytorch_net`) and `MemoryNLNet` (`pytorch_nl_net`) firing live!

---

## 1:15 – 1:50 | Time-Travel Replay & Grounded Agent RAG Context
1. Click **Replay** in the **Time Travel** bar:
   - Watch the graph step automatically through `2026-01-15 → 2026-04-01 → 2026-06-15 → 2026-09-01 → Live` as `Server A` flips Grey, rumors appear Red, and downstream nodes flip Amber (`Stale Risk`).
2. Switch to the **Retrieve** tab, type `"Server A python version"`, test `production` (`3.12` #1) vs `staging` (`3.13` #1), and point out the **Agent Grounded Prompt Context** block (`/context-pack`) showing cited active facts, `STALE_RISK` warnings, and explicitly excluded historical/rejected claims.

---

## 1:50 – 2:30 | Plain-English Ingestion + 50-Case Benchmark
1. Switch back to **Decisions**, paste a plain-English statement:
   `"Auth Service upgraded to FastAPI 0.115 in production on 2026-10-01, reported by devops"`
   and click **Ingest Memory** → show the `REPLACE` Decision Card (`extractor: pytorch_nl_net`) and downstream cascade.
2. Open the **Benchmark (50)** tab:
   - Show the **PyTorch Multi-Layer Deep Neural Stack** card (**7,533,671 trainable parameters · 79 layers**: `MemoryNLNet` + `MemoryConflictNet`) and 4-model comparison table.
   - Show the **50-Case Conflicting-Fact Evaluation**: **MemoryMesh 50/50 (100.0%)** vs **Naive Keyword 12/50 (24.0%)** vs **TF-IDF Cosine RAG 11/50 (22.0%)**, plus **16/20 (80.0%)** on unseen Out-of-Distribution conflict pairs.
- **Close:** "MemoryMesh gives AI agents conflict-free, auditable, time-aware memory. Thank you!"
