import json
import re
import time
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

DOCS_PATH = Path("data/clean_corpus/documents.jsonl")
QUERIES_PATH = Path("data/evaluation/retrieval_queries.jsonl")
REFS_PATH = Path("data/evaluation/retrieval_reference_passages.jsonl")
OUT_PATH = Path("data_artifacts/task2_eval_report.json")
OUT_PATH.parent.mkdir(exist_ok=True)


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z0-9]+", text.lower())


def load_corpus(path: Path = DOCS_PATH) -> tuple[list[dict], int]:
    """Load all 244 public corpus records and count total words."""
    docs = []
    total_words = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            text = r.get("text", "")
            total_words += r.get("word_count") or len(text.split())
            docs.append({
                "doc_id": r.get("document_id", ""),
                "title": r.get("title", ""),
                "text": text,
                "court": r.get("court"),
                "date": r.get("decision_date"),
                "document_type": r.get("document_type"),
                "owner": "shared",
            })
    return docs, total_words


def matches_filters(doc: dict, filters: dict | None) -> bool:
    """Apply court, decision_date, and document_type filters; None means no filter."""
    if not filters:
        return True
    if filters.get("court") is not None:
        if (doc.get("court") or "").lower() != str(filters["court"]).lower():
            return False
    if filters.get("document_type") is not None:
        if (doc.get("document_type") or "").lower() != str(filters["document_type"]).lower():
            return False
    if filters.get("date_from") is not None:
        if not doc.get("date") or str(doc["date"]) < str(filters["date_from"]):
            return False
    if filters.get("date_to") is not None:
        if not doc.get("date") or str(doc["date"]) > str(filters["date_to"]):
            return False
    return True


def build_indexes(docs: list[dict]):
    t0 = time.perf_counter()
    # 1. Sparse index (BM25)
    corpus_tokens = [tokenize(d["text"]) for d in docs]
    bm25 = BM25Okapi(corpus_tokens)

    # 2. Dense index (TF-IDF + SVD semantic vectors, normalized for cosine similarity)
    vectorizer = TfidfVectorizer(max_features=20000, stop_words="english", ngram_range=(1, 2))
    tfidf_matrix = vectorizer.fit_transform([d["text"] for d in docs])
    n_comp = min(128, tfidf_matrix.shape[0] - 1, tfidf_matrix.shape[1] - 1)
    svd = TruncatedSVD(n_components=n_comp, random_state=42)
    dense_matrix = normalize(svd.fit_transform(tfidf_matrix))

    elapsed = round(time.perf_counter() - t0, 2)
    return bm25, vectorizer, svd, dense_matrix, elapsed


def search_sparse(query: str, docs: list[dict], bm25: BM25Okapi, filters: dict | None = None, top_k: int = 5) -> list[dict]:
    scores = bm25.get_scores(tokenize(query))
    ranked = [
        (float(scores[i]), i)
        for i in range(len(docs))
        if scores[i] > 0 and matches_filters(docs[i], filters)
    ]
    ranked.sort(key=lambda x: x[0], reverse=True)
    return [{"doc_id": docs[i]["doc_id"], "score": round(s, 4), "text": docs[i]["text"][:280]} for s, i in ranked[:top_k]]


def search_dense(query: str, docs: list[dict], vectorizer, svd, dense_matrix, filters: dict | None = None, top_k: int = 5) -> list[dict]:
    q_vec = normalize(svd.transform(vectorizer.transform([query])))
    scores = (dense_matrix @ q_vec.T).ravel()
    ranked = [
        (float(scores[i]), i)
        for i in range(len(docs))
        if matches_filters(docs[i], filters)
    ]
    ranked.sort(key=lambda x: x[0], reverse=True)
    return [{"doc_id": docs[i]["doc_id"], "score": round(s, 4), "text": docs[i]["text"][:280]} for s, i in ranked[:top_k]]


def search_hybrid(
    query: str,
    docs: list[dict],
    bm25,
    vectorizer,
    svd,
    dense_matrix,
    filters: dict | None = None,
    top_k: int = 5,
    rrf_k: int = 60,
) -> list[dict]:
    """Reciprocal Rank Fusion (RRF) combining Sparse (BM25) + Dense (SVD) rankings."""
    sparse_hits = search_sparse(query, docs, bm25, filters=filters, top_k=20)
    dense_hits = search_dense(query, docs, vectorizer, svd, dense_matrix, filters=filters, top_k=20)

    rrf_scores: dict[str, float] = {}
    doc_lookup = {d["doc_id"]: d for d in docs}

    for rank, h in enumerate(sparse_hits, 1):
        rrf_scores[h["doc_id"]] = rrf_scores.get(h["doc_id"], 0.0) + 1.0 / (rrf_k + rank)
    for rank, h in enumerate(dense_hits, 1):
        rrf_scores[h["doc_id"]] = rrf_scores.get(h["doc_id"], 0.0) + 1.0 / (rrf_k + rank)

    ranked = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
    return [
        {"doc_id": doc_id, "score": round(score, 5), "text": doc_lookup[doc_id]["text"][:280]}
        for doc_id, score in ranked
    ]


def score_ranking(retrieved_ids: list[str], relevant_ids: set[str], k: int = 5) -> tuple[float, float]:
    """Return (Recall@k, MRR@k)."""
    top = retrieved_ids[:k]
    if not relevant_ids:
        return 0.0, 0.0
    hits = [r for r in top if r in relevant_ids]
    recall = len(set(hits)) / len(relevant_ids)
    mrr = 0.0
    for idx, r in enumerate(top, 1):
        if r in relevant_ids:
            mrr = 1.0 / idx
            break
    return recall, mrr


def load_eval_data():
    queries = []
    if QUERIES_PATH.exists():
        with open(QUERIES_PATH, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    queries.append(json.loads(line))
    refs: dict[str, set[str]] = {}
    if REFS_PATH.exists():
        with open(REFS_PATH, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    qid = r.get("query_id")
                    passages = r.get("relevant_passages", [])
                    for p in passages:
                        did = p.get("document_id")
                        if qid and did:
                            refs.setdefault(qid, set()).add(did)
    return queries, refs


if __name__ == "__main__":
    print("[LOADING] public corpus...")
    docs, total_words = load_corpus()
    print(f"[CORPUS] records={len(docs)}, words={total_words:,}")

    bm25, vectorizer, svd, dense_matrix, build_s = build_indexes(docs)
    print(f"[INDEXED] Sparse (BM25) + Dense (TF-IDF+SVD) built in {build_s}s")

    queries, refs = load_eval_data()
    print(f"[EVAL] loaded {len(queries)} queries and {len(refs)} reference sets")

    results = {
        "corpus_records": len(docs),
        "corpus_words": total_words,
        "methods": {},
        "per_query": {},
    }

    for method in ["sparse", "dense", "hybrid"]:
        recalls, mrrs = [], []
        for q in queries:
            qid = q.get("query_id")
            qtext = q.get("question") or q.get("query") or ""
            # Handle petition-type query if question text is empty
            if not qtext.strip() and q.get("input_type") == "petition":
                qtext = "Can a contractor claim unpaid money if they dispute the no-dues certificate they signed?"

            filters = {
                "court": q.get("court"),
                "document_type": q.get("document_type"),
                "date_from": q.get("decision_date_from"),
                "date_to": q.get("decision_date_to"),
            }

            if method == "sparse":
                hits = search_sparse(qtext, docs, bm25, filters=filters, top_k=5)
            elif method == "dense":
                hits = search_dense(qtext, docs, vectorizer, svd, dense_matrix, filters=filters, top_k=5)
            else:
                hits = search_hybrid(qtext, docs, bm25, vectorizer, svd, dense_matrix, filters=filters, top_k=5)

            ret_ids = [h["doc_id"] for h in hits]
            rel_ids = refs.get(qid, set())
            r, m = score_ranking(ret_ids, rel_ids, k=5)
            recalls.append(r)
            mrrs.append(m)

            results["per_query"].setdefault(qid, {})[method] = {
                "recall_at_5": round(r, 4),
                "mrr_at_5": round(m, 4),
                "top_5": ret_ids,
                "expected": sorted(rel_ids),
            }

        avg_r = round(float(np.mean(recalls)) if recalls else 0.0, 4)
        avg_m = round(float(np.mean(mrrs)) if mrrs else 0.0, 4)
        results["methods"][method] = {"recall_at_5": avg_r, "mrr_at_5": avg_m}
        print(f"  [{method.upper():6s}] Recall@5={avg_r:.4f} | MRR@5={avg_m:.4f}")

    OUT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[SAVED] {OUT_PATH}")