import json
import re
import time
from pathlib import Path

import networkx as nx
from rank_bm25 import BM25Okapi

PASSAGES_PATH = Path("data_artifacts/corpus_passages.jsonl")
EXTRACTED_PATH = Path("data_artifacts/task1_extracted.json")
OUT_DIR = Path("data_artifacts")
OUT_DIR.mkdir(exist_ok=True)


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z0-9]+", text.lower())


def load_all_passages() -> list[dict]:
    records = []
    # 1. Public corpus (3,778 passages -> owner="shared")
    with open(PASSAGES_PATH, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            r["owner"] = "shared"
            records.append(r)

    # 2. Client matter PDFs + extracted public pages
    if EXTRACTED_PATH.exists():
        data = json.loads(EXTRACTED_PATH.read_text(encoding="utf-8"))
        for i, doc in enumerate(data.get("documents", [])):
            if doc.get("method", "").startswith("ocr_failed"):
                continue
            records.append({
                "passage_id": f"ext_{i}",
                "document_id": doc["file"],
                "start_char": 0,
                "end_char": len(doc["text"]),
                "owner": doc["owner"],
                "text": doc["text"],
            })
    return records


def build_bm25_index(records: list[dict]) -> BM25Okapi:
    corpus_tokens = [tokenize(r["text"]) for r in records]
    return BM25Okapi(corpus_tokens)


def search_bm25(
    query: str,
    records: list[dict],
    bm25: BM25Okapi,
    active_matter: str = "matter-a",
    top_k: int = 5,
) -> list[dict]:
    t0 = time.perf_counter()
    q_tokens = tokenize(query)
    scores = bm25.get_scores(q_tokens)

    # Hard client isolation: only 'shared' + active_matter allowed
    allowed = {"shared", active_matter}
    ranked = []
    for idx, score in enumerate(scores):
        rec = records[idx]
        if rec["owner"] not in allowed:
            continue
        if score > 0:
            ranked.append((float(score), rec))

    ranked.sort(key=lambda x: x[0], reverse=True)
    latency_ms = round((time.perf_counter() - t0) * 1000, 2)

    results = []
    for score, rec in ranked[:top_k]:
        results.append({
            "score": round(score, 4),
            "passage_id": rec["passage_id"],
            "document_id": rec["document_id"],
            "owner": rec["owner"],
            "start_char": rec["start_char"],
            "end_char": rec["end_char"],
            "snippet": rec["text"][:280].replace("\n", " "),
            "latency_ms": latency_ms,
        })
    return results


def build_legal_graph(records: list[dict]) -> nx.Graph:
    G = nx.Graph()
    sec_pat = re.compile(r"\bSection\s+\d+[A-Z]?\b", re.IGNORECASE)
    for rec in records[:250]:  # fast lightweight graph from first 250 passages
        doc_node = rec["document_id"]
        sections = set(m.group(0).title() for m in sec_pat.finditer(rec["text"]))
        for sec in sections:
            G.add_edge(doc_node, sec, relation="cites")
    return G


if __name__ == "__main__":
    print("[LOADING] passages...")
    records = load_all_passages()
    print(f"[LOADED] total_records={len(records)}")

    t0 = time.perf_counter()
    bm25 = build_bm25_index(records)
    print(f"[INDEXED] BM25 built in {round(time.perf_counter() - t0, 2)}s")

    # Quick test query
    query = "Section 73 breach of contract damages"
    hits = search_bm25(query, records, bm25, active_matter="matter-a", top_k=5)
    print(f"\n[QUERY] {query} (matter-a isolation)")
    for i, h in enumerate(hits, 1):
        print(f"  {i}. [{h['owner']}] {h['document_id']} (score={h['score']}, {h['latency_ms']}ms)")
        print(f"     {h['snippet'][:140]}...")

    # Build lightweight NetworkX graph
    G = build_legal_graph(records)
    graph_stats = {"nodes": G.number_of_nodes(), "edges": G.number_of_edges()}
    print(f"\n[GRAPH] nodes={graph_stats['nodes']}, edges={graph_stats['edges']}")

    nx.write_gml(G, OUT_DIR / "legal_graph.gml")
    print(f"[SAVED] {OUT_DIR / 'legal_graph.gml'}")