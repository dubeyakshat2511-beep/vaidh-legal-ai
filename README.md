# Vaidh – Local Legal AI Assistant

**Submitted by:** Akshat Dubey (B.Tech CS, 3rd Year)
**Under the guidance of:** Prof. Ashutosh Modi

A local, zero-API-cost legal AI assistant designed to run on a standard CPU laptop (Intel Core i5, 8 GB RAM) with strict client isolation and fail-safe error handling.

## Pipeline Overview
- **Task 1 (`task1_ingest.py`):** PDF extraction with `try/except` fail-safe handling and `owner` tagging (`matter-a`, `matter-b`, `shared`).
- **Task 2 (`task2_part1_eval.py`, `task2_part2_graph.py`):** Pre-filtered Hybrid Search (**BM25** + **TF-IDF/SVD**) and a **67-node / 68-edge Knowledge Graph (GraphRAG)**.
- **Task 3 (`task3_prepare_data.py`, `task3_train_reranker.py`):** Lightweight reranker saved with `joblib.dump`, trained using a **query-level split** to prevent data leakage.
- **Task 4 (`task4_part1_compare.py`, `task4_part2_meeting.py`):** Deterministic PDF diffing (`v1` vs. `v2`) and meeting summary extraction.
- **Task 5 (`task5_dependability.py`):** Scoped caching (`(owner, query)`), isolation checks (`leaks_detected=0`), version warnings, and safe failure tests.
- **Judiciary Upgrades (`src/judiciary_upgrades.py`):** Disputed-Issues Matrix table view and GraphRAG-based Precedent Alert lookup.

## Key Results & Artifacts
| Metric / Check | Result | Artifact |
| :--- | :--- | :--- |
| **Hybrid Search (244 records)** | Recall@5: `1.0000` \| MRR@5: `0.8833` | `data_artifacts/task2_eval_report.json` |
| **GraphRAG (67 nodes, 68 edges)** | Backed by exact text; Q01/Q02/Q09 avg R@5: `1.0000` | `data_artifacts/task2_part2_graph.json` |
| **Reranker Ablation (Config B)** | Val MRR@5: `1.0000` (vs. `0.8333` Config A) | `data_artifacts/reranker_config_b.joblib` |
| **Claim Checks (C01–C09)** | `9/9` accuracy (`1.0000`), `false_accepts=0` | `data_artifacts/task4_part1_report.json` |
| **Scoped Cache & Isolation** | `97.43 ms` → `49.97 ms/req` (~49% faster), `leaks=0` | `data_artifacts/task5_dependability_report.json` |

## Future Scope (Judiciary & Research Extensions)
- **Automated Overruled Edge Extraction:** Extend Task 2's GraphRAG (`legal_graph.gml`) with regex/NLP extraction of directional `OVERRULES`, `DISTINGUISHES`, and `FOLLOWS` edges to automatically trigger precedent alerts.
- **Disputed-Issues Matrix Enhancements:** Add direct PDF page-level citation links inside every cell of the 3-column matrix.

## AI Assistance Disclosure
During the development of Vaidh, I used AI tools for code scaffolding, syntax debugging, documentation phrasing, and exploring alternative implementation patterns. All core architectural and engineering decisions—including designing a 100% local, zero-API-cost CPU pipeline for an 8 GB RAM environment, enforcing pre-filtered client isolation (matter-a vs. matter-b), combining BM25, TF-IDF + SVD, and a 67-node / 68-edge Knowledge Graph (GraphRAG), training a joblib-persisted reranker with a query-level split to prevent data leakage, using deterministic PDF diffing (v1 vs. v2), and implementing scoped caching with try/except fail-safe error handling—were made independently. Every experiment, edge case, and failure mode reported in this submission was executed, verified, and understood locally by me.