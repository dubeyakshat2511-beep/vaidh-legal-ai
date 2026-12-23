# Vaidh — Local Legal AI Assistant

**Submitted by:** Akshat Dubey (B.Tech CS, 3rd Year)  
**Under the guidance of:** Prof. Ashutosh Modi  

A local, zero-API-cost legal AI assistant designed to run on a standard CPU laptop (Intel Core i5, 8 GB RAM) with strict client isolation and fail-safe error handling.

## Pipeline Overview
- **Task 1 (`task1_ingest.py`):** PDF extraction with `try/except` fail-safe handling and `owner` tagging (`matter-a`, `matter-b`, `shared`).
- **Task 2 (`task2_part1_eval.py`, `task2_part2_graph.py`):** Pre-filtered Hybrid Search (**BM25** + **TF-IDF/SVD**) and a **67-node / 68-edge Knowledge Graph (GraphRAG)**.
- **Task 3 (`task3_prepare_data.py`, `task3_train_reranker.py`):** Lightweight reranker saved with `joblib.dump`, trained using a **query-level split** to prevent data leakage.
- **Task 4 (`task4_part1_compare.py`, `task4_part2_meeting.py`):** Deterministic PDF diffing (`v1` vs. `v2`) and meeting summary extraction.
- **Task 5 (`task5_dependability.py`):** Scoped caching (`(owner, query)`), isolation checks (`leaks_detected=0`), version warnings, and safe failure tests.

## Quick Setup & Run
```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python src/task2_part1_eval.py
python src/task3_train_reranker.py
python src/task4_part1_compare.py
python src/task5_dependability.py
streamlit run app.py
```
Limitations & Notes
CPU constraint: Heavy LLMs/embeddings were skipped to keep execution fast and private on 8 GB RAM; this trades off some deep paraphrasing for speed and deterministic accuracy.

Demo simplifications: VERSION_MAP (v1 → v2) is hardcoded, pymupdf/pytesseract are optional, and Streamlit shows a harmless use_container_width deprecation warning.


AI Assistance Disclosure
I used AI tools for code scaffolding, syntax debugging, and phrasing. All core design decisions—local CPU pipeline, pre-filtered isolation, query-level split, deterministic diffing, scoped caching, and fail-safe handling—were made independently, and every script and edge case was tested and verified locally by me.
