import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
import task2_part1_eval as t2p1

PAIRS_PATH = Path("data_artifacts/task3_train_pairs.jsonl")
REPORT_PATH = Path("data_artifacts/task3_reranker_report.json")
MODEL_A_PATH = Path("data_artifacts/reranker_config_a.joblib")
MODEL_B_PATH = Path("data_artifacts/reranker_config_b.joblib")


def tok(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z0-9]+", text.lower())


def extract_features(
    pairs: list[dict],
    tfidf: TfidfVectorizer | None = None,
    use_tfidf: bool = False,
) -> np.ndarray:
    """
    Config A (use_tfidf=False): 4 lexical overlap features.
    Config B (use_tfidf=True):  same 4 lexical features + 1 TF-IDF cosine similarity feature.
    """
    rows = []
    q_texts = [p["question"] for p in pairs]
    p_texts = [p["passage"] for p in pairs]

    cos_sims = None
    if use_tfidf and tfidf is not None:
        q_mat = tfidf.transform(q_texts)
        p_mat = tfidf.transform(p_texts)
        cos_sims = np.asarray(q_mat.multiply(p_mat).sum(axis=1)).ravel()

    for i, p in enumerate(pairs):
        qt = tok(p["question"])
        pt = tok(p["passage"])
        qs, ps = set(qt), set(pt)
        inter = len(qs & ps)
        union = max(1, len(qs | ps))
        overlap_ratio = inter / max(1, len(qs))
        jaccard = inter / union
        density = inter / max(1, len(pt))
        len_ratio = min(1.0, len(pt) / 100.0)

        feat = [overlap_ratio, jaccard, density, len_ratio]
        if use_tfidf and cos_sims is not None:
            feat.append(float(cos_sims[i]))
        rows.append(feat)

    return np.array(rows, dtype=np.float32)


def mrr_at_k_grouped(pairs: list[dict], scores: np.ndarray, k: int = 5) -> float:
    """Compute average MRR@k grouped by question_id."""
    grouped = defaultdict(list)
    for p, s in zip(pairs, scores):
        grouped[p["question_id"]].append((float(s), int(p["label"])))

    mrrs = []
    for qid, items in grouped.items():
        items.sort(key=lambda x: x[0], reverse=True)
        rr = 0.0
        for rank, (_, label) in enumerate(items[:k], 1):
            if label == 1:
                rr = 1.0 / rank
                break
        mrrs.append(rr)
    return float(np.mean(mrrs)) if mrrs else 0.0


def build_model():
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(C=1.0, max_iter=500, random_state=42),
    )


def main():
    # 1. Load checked training/validation pairs
    pairs = []
    with open(PAIRS_PATH, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                pairs.append(json.loads(line))

    train_pairs = [p for p in pairs if p["split"] == "train"]
    val_pairs = [p for p in pairs if p["split"] == "val"]
    y_train = np.array([p["label"] for p in train_pairs])
    y_val = np.array([p["label"] for p in val_pairs])

    print(f"[DATA] total={len(pairs)} | train={len(train_pairs)} | val={len(val_pairs)}")

    # Fit TF-IDF on train split only (no leakage into val)
    tfidf_val = TfidfVectorizer(max_features=10000, stop_words="english", ngram_range=(1, 2))
    tfidf_val.fit([p["question"] for p in train_pairs] + [p["passage"] for p in train_pairs])

    # 2. Ablation on train -> held-out val
    X_tr_a = extract_features(train_pairs, use_tfidf=False)
    X_va_a = extract_features(val_pairs, use_tfidf=False)
    model_a_val = build_model().fit(X_tr_a, y_train)
    probs_a_val = model_a_val.predict_proba(X_va_a)[:, 1]
    preds_a_val = (probs_a_val >= 0.5).astype(int)
    mrr_a_val = round(mrr_at_k_grouped(val_pairs, probs_a_val, k=5), 4)
    acc_a_val = round(float(accuracy_score(y_val, preds_a_val)), 4)

    X_tr_b = extract_features(train_pairs, tfidf=tfidf_val, use_tfidf=True)
    X_va_b = extract_features(val_pairs, tfidf=tfidf_val, use_tfidf=True)
    model_b_val = build_model().fit(X_tr_b, y_train)
    probs_b_val = model_b_val.predict_proba(X_va_b)[:, 1]
    preds_b_val = (probs_b_val >= 0.5).astype(int)
    mrr_b_val = round(mrr_at_k_grouped(val_pairs, probs_b_val, k=5), 4)
    acc_b_val = round(float(accuracy_score(y_val, preds_b_val)), 4)

    print(f"\n[VALIDATION ABLATION]")
    print(f"  Config A (Lexical only):      Val MRR@5={mrr_a_val:.4f} | Val Acc={acc_a_val:.4f}")
    print(f"  Config B (Lexical + TF-IDF):  Val MRR@5={mrr_b_val:.4f} | Val Acc={acc_b_val:.4f}")

    selected = "config_b" if mrr_b_val >= mrr_a_val else "config_a"
    print(f"  -> Selected by Val MRR@5: {selected.upper()}")

    # 3. Retrain both on ALL 72 checked pairs and freeze checkpoints
    y_all = np.array([p["label"] for p in pairs])
    tfidf_full = TfidfVectorizer(max_features=10000, stop_words="english", ngram_range=(1, 2))
    tfidf_full.fit([p["question"] for p in pairs] + [p["passage"] for p in pairs])

    final_a = build_model().fit(extract_features(pairs, use_tfidf=False), y_all)
    final_b = build_model().fit(extract_features(pairs, tfidf=tfidf_full, use_tfidf=True), y_all)

    joblib.dump({"model": final_a, "use_tfidf": False}, MODEL_A_PATH)
    joblib.dump({"model": final_b, "tfidf": tfidf_full, "use_tfidf": True}, MODEL_B_PATH)
    print(f"\n[FROZEN] Saved {MODEL_A_PATH} and {MODEL_B_PATH}")

    # 4. Evaluate on Task 2's exact Hybrid top-20 candidate pool (Q01-Q10)
    docs, _ = t2p1.load_corpus()
    bm25, vec, svd, dense_mat, _ = t2p1.build_indexes(docs)
    queries, refs = t2p1.load_eval_data()

    rec_base, mrr_base = [], []
    rec_a, mrr_a = [], []
    rec_b, mrr_b = [], []
    per_query = []

    for q in queries:
        qid = q.get("query_id")
        qtext = q.get("question") or ""
        if not qtext.strip() and q.get("input_type") == "petition":
            qtext = "Can a contractor claim unpaid money if they dispute the no-dues certificate they signed?"

        filters = {
            "court": q.get("court"),
            "document_type": q.get("document_type"),
            "date_from": q.get("decision_date_from"),
            "date_to": q.get("decision_date_to"),
        }
        rel_ids = refs.get(qid, set())

        # Retrieve ONE shared Hybrid top-20 pool
        pool = t2p1.search_hybrid(qtext, docs, bm25, vec, svd, dense_mat, filters=filters, top_k=20)
        pool_pairs = [{"question": qtext, "passage": h["text"]} for h in pool]

        base_top5 = [h["doc_id"] for h in pool[:5]]
        rb, mb = t2p1.score_ranking(base_top5, rel_ids, k=5)
        rec_base.append(rb)
        mrr_base.append(mb)

        # Score with frozen Config A
        scores_a = final_a.predict_proba(extract_features(pool_pairs, use_tfidf=False))[:, 1]
        order_a = [pool[i]["doc_id"] for i in np.argsort(-scores_a)][:5]
        ra, ma = t2p1.score_ranking(order_a, rel_ids, k=5)
        rec_a.append(ra)
        mrr_a.append(ma)

        # Score with frozen Config B
        scores_b = final_b.predict_proba(extract_features(pool_pairs, tfidf=tfidf_full, use_tfidf=True))[:, 1]
        order_b = [pool[i]["doc_id"] for i in np.argsort(-scores_b)][:5]
        rb_mod, mb_mod = t2p1.score_ranking(order_b, rel_ids, k=5)
        rec_b.append(rb_mod)
        mrr_b.append(mb_mod)

        per_query.append({
            "query_id": qid,
            "pool_size": len(pool),
            "hybrid_top5": base_top5,
            "config_a_top5": order_a,
            "config_b_top5": order_b,
            "hybrid_r5": round(rb, 4),
            "hybrid_mrr5": round(mb, 4),
            "config_a_r5": round(ra, 4),
            "config_a_mrr5": round(ma, 4),
            "config_b_r5": round(rb_mod, 4),
            "config_b_mrr5": round(mb_mod, 4),
        })

    avg = lambda xs: round(float(np.mean(xs)) if xs else 0.0, 4)

    print(f"\n[TASK 2 PUBLIC EVAL — HYBRID TOP-20 RERANKING (Q01-Q10)]")
    print(f"  Hybrid Original:          Recall@5={avg(rec_base):.4f} | MRR@5={avg(mrr_base):.4f}")
    print(f"  Hybrid + Config A (Lex):  Recall@5={avg(rec_a):.4f} | MRR@5={avg(mrr_a):.4f}")
    print(f"  Hybrid + Config B (TFIDF):Recall@5={avg(rec_b):.4f} | MRR@5={avg(mrr_b):.4f}")

    report = {
        "total_pairs": len(pairs),
        "train_pairs": len(train_pairs),
        "val_pairs": len(val_pairs),
        "selected_model": selected,
        "validation": {
            "config_a": {"mrr_at_5": mrr_a_val, "accuracy": acc_a_val},
            "config_b": {"mrr_at_5": mrr_b_val, "accuracy": acc_b_val},
        },
        "public_eval_top20_rerank": {
            "hybrid_original": {"recall_at_5": avg(rec_base), "mrr_at_5": avg(mrr_base)},
            "config_a": {"recall_at_5": avg(rec_a), "mrr_at_5": avg(mrr_a)},
            "config_b": {"recall_at_5": avg(rec_b), "mrr_at_5": avg(mrr_b)},
        },
        "checkpoints": [str(MODEL_A_PATH), str(MODEL_B_PATH)],
        "per_query": per_query,
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[SAVED] {REPORT_PATH}")


if __name__ == "__main__":
    main()