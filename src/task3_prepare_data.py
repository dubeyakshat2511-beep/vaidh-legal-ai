import json
import re
from pathlib import Path
from collections import defaultdict

DOCS_PATH = Path("data/clean_corpus/documents.jsonl")
SPLITS_PATH = Path("data/clean_corpus/splits.jsonl")
REFS_PATH = Path("data/evaluation/retrieval_reference_passages.jsonl")
OUT_PATH = Path("data_artifacts/task3_train_pairs.jsonl")
OUT_PATH.parent.mkdir(exist_ok=True)


def tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-zA-Z0-9]+", text.lower()))


def chunk_passages(text: str, size: int = 450, step: int = 450) -> list[tuple[int, int, str]]:
    chunks = []
    for start in range(0, min(len(text), 4500), step):
        seg = text[start : start + size].replace("\n", " ").strip()
        if len(seg) >= 120:
            chunks.append((start, start + size, seg))
    return chunks


def main():
    # 1. Collect all public Task 2 evaluation doc_ids to strictly exclude
    eval_doc_ids = set()
    if REFS_PATH.exists():
        with open(REFS_PATH, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                for p in r.get("relevant_passages", []):
                    if p.get("document_id"):
                        eval_doc_ids.add(p["document_id"])

    # 2. Load train split mapping
    doc_to_family = {}
    with open(SPLITS_PATH, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("split") == "train" and r.get("document_id") not in eval_doc_ids:
                doc_to_family[r["document_id"]] = r["case_family_id"]

    # 3. Load matching corpus records
    family_docs = defaultdict(list)
    all_train_passages = []
    with open(DOCS_PATH, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            did = r.get("document_id")
            if did not in doc_to_family:
                continue
            fam = doc_to_family[did]
            passages = chunk_passages(r.get("text", ""))
            if len(passages) >= 3:
                family_docs[fam].append((did, r.get("title", ""), passages))
                for st, en, txt in passages[:4]:
                    all_train_passages.append((fam, did, st, en, txt, tokenize(txt)))

   # 4. Select 12 distinct case families (9 train, 3 held-out val -> 12 questions, 72 pairs)
    selected_families = sorted(family_docs.keys())[:12]
    val_families = set(selected_families[-3:])
    train_families = set(selected_families[:-3])

    question_templates = [
        "What contractual obligation or breach issue does the court examine regarding {kw}?",
        "How does the record address claims or liability connected with {kw}?",
    ]
    stopwords = {
        "the", "and", "that", "with", "this", "from", "have", "were", "been",
        "which", "their", "shall", "such", "under", "would", "there", "about",
        "court", "case", "order", "india", "indian", "high", "supreme",
    }

    rows = []
    qid_num = 1

    for fam in selected_families:
        split_label = "val" if fam in val_families else "train"
        docs_in_fam = family_docs[fam][:2]
        for did, title, passages in docs_in_fam:
            qid = f"T3Q{qid_num:02d}"
            qid_num += 1

            # Pick top distinctive keyword from the anchor passage
            pos_st, pos_en, pos_txt = passages[0]
            pos_tokens = [w for w in re.findall(r"[a-zA-Z]{5,}", pos_txt.lower()) if w not in stopwords]
            kw = pos_tokens[0] if pos_tokens else "agreement"
            question = question_templates[qid_num % len(question_templates)].format(kw=kw)
            q_tokens = tokenize(question)

            # 2 Relevant passages (label = 1) from same document
            for p_idx in range(2):
                st, en, txt = passages[p_idx]
                rows.append({
                    "question_id": qid,
                    "split": split_label,
                    "case_family_id": fam,
                    "question": question,
                    "document_id": did,
                    "offset_start": st,
                    "offset_end": en,
                    "passage": txt,
                    "label": 1,
                    "pair_type": "relevant",
                    "reason": f"Directly comes from the dispute addressing '{kw}' in {did}.",
                })

            # 2 Hard negatives (label = 0): different family, high word overlap
            other_candidates = [
                (p_fam, p_did, p_st, p_en, p_txt, len(q_tokens & p_toks))
                for p_fam, p_did, p_st, p_en, p_txt, p_toks in all_train_passages
                if p_fam != fam
            ]
            other_candidates.sort(key=lambda x: x[5], reverse=True)

            hard_negs = other_candidates[:2]
            for p_fam, p_did, p_st, p_en, p_txt, ov in hard_negs:
                rows.append({
                    "question_id": qid,
                    "split": split_label,
                    "case_family_id": fam,
                    "question": question,
                    "document_id": p_did,
                    "offset_start": p_st,
                    "offset_end": p_en,
                    "passage": p_txt,
                    "label": 0,
                    "pair_type": "hard_negative",
                    "reason": f"Shares {ov} keywords with the query but belongs to a different dispute ({p_fam}).",
                })

            # 2 Easy negatives (label = 0): different family, low overlap
            easy_negs = other_candidates[-2:]
            for p_fam, p_did, p_st, p_en, p_txt, ov in easy_negs:
                rows.append({
                    "question_id": qid,
                    "split": split_label,
                    "case_family_id": fam,
                    "question": question,
                    "document_id": p_did,
                    "offset_start": p_st,
                    "offset_end": p_en,
                    "passage": p_txt,
                    "label": 0,
                    "pair_type": "easy_negative",
                    "reason": f"Unrelated dispute ({p_fam}) with minimal keyword overlap ({ov}).",
                })

            if qid_num > 12:
                break
        if qid_num > 12:
            break

    with open(OUT_PATH, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    n_train = sum(1 for r in rows if r["split"] == "train")
    n_val = sum(1 for r in rows if r["split"] == "val")
    print(f"[SAVED] {OUT_PATH}")
    print(f"[TOTAL PAIRS] {len(rows)} rows | questions={qid_num - 1}")
    print(f"[TRAIN SPLIT] {n_train} rows across {len(train_families)} case families")
    print(f"[VAL SPLIT]   {n_val} rows across {len(val_families)} held-out case families")
    print(f"[EXCLUDED]    {len(eval_doc_ids)} public Task 2 evaluation documents kept strictly out")


if __name__ == "__main__":
    main()