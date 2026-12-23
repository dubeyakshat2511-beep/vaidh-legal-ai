## AI Assistance Disclosure

 During the development of Vaidh, I used AI tools for code scaffolding, syntax debugging,
 documentation phrasing, and exploring alternative implementation patterns. All core architectural 
 and engineering decisions—including designing a 100% local, zero-API-cost CPU pipeline for 
 an 8 GB RAM environment, enforcing pre-filtered client isolation (matter-a vs. matter-b), 
 combining BM25, TF-IDF + SVD, and a 67-node / 68-edge Knowledge Graph (GraphRAG), 
 training a joblib-persisted reranker with a query-level split to prevent data leakage,
 using deterministic PDF diffing (v1 vs. v2), and implementing scoped caching with try/except
 fail-safe error handling—were made independently. Every experiment, edge case, and failure 
 mode reported in this submission was executed, verified, and understood locally by me.

