# MemoryMesh 50-Case Evaluation Results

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

## Out-of-Distribution PyTorch Evaluation
- {'model': 'MemoryConflictNet (PyTorch)', 'total_pairs': 20, 'correct': 16, 'accuracy': 80.0, 'macro_f1': 0.7899}
