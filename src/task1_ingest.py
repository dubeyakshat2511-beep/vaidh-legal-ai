import hashlib
import json
import re
from pathlib import Path

import fitz  # pymupdf
from PIL import Image
import pytesseract

# Exact dataset path in OneDrive Documents
DATA_ROOT = Path(r"C:\Applied_AI_Student_Pack")
OUT_DIR = Path("data_artifacts")
OUT_DIR.mkdir(exist_ok=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_page(pdf_path: Path, page_num_1based: int, ocr_lang: str = "eng") -> dict:
    doc = fitz.open(pdf_path)
    page = doc[page_num_1based - 1]
    native_text = page.get_text("text").strip()
    method = "native"
    text = native_text

    # Agar selectable text bahut kam hai (scanned PDF), toh OCR par switch karo
    if len(native_text) < 40:
        method = f"ocr_{ocr_lang}"
        try:
            pix = page.get_pixmap(dpi=200)
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            text = pytesseract.image_to_string(img, lang=ocr_lang).strip()
        except Exception as e:
            text = f"[OCR_UNAVAILABLE: {e}]"
            method = f"ocr_failed_{ocr_lang}"

    doc.close()
    return {
        "file": str(pdf_path.relative_to(DATA_ROOT)),
        "page": page_num_1based,
        "method": method,
        "sha256": sha256_file(pdf_path),
        "char_count": len(text),
        "text": text,
    }


def extract_entities(text: str) -> list[dict]:
    patterns = [
        ("AMOUNT", r"(?:INR|Rs\.?|₹)\s*[\d,]+(?:\.\d{1,2})?"),
        ("DATE", r"\b\d{1,2}\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{4}\b"),
        ("LAW_REF", r"\bSection\s+\d+[A-Z]?\b"),
    ]
    found = []
    for label, pat in patterns:
        for m in re.finditer(pat, text, flags=re.IGNORECASE):
            found.append({
                "label": label,
                "text": m.group(0),
                "start": m.start(),
                "end": m.end(),
            })
    return found


def cer_score(reference: str, hypothesis: str) -> float:
    ref = " ".join(reference.split())
    hyp = " ".join(hypothesis.split())
    if not ref:
        return 0.0 if not hyp else 1.0
    m, n = len(ref), len(hyp)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, n + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            prev, dp[j] = dp[j], min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
    return round(dp[n] / m, 4)


def run_task1():
    print(f"[DATA_ROOT] {DATA_ROOT}")
    if not DATA_ROOT.exists():
        raise FileNotFoundError(f"Folder nahi mila: {DATA_ROOT}")

    # Exact 4 public pages + 5 one-page client PDFs
    targets = [
        ("data/raw_pdfs/statute-contract_source_en.pdf", 31, "shared", "eng"),
        ("data/raw_pdfs/statute_contract_source_hi.pdf", 2, "shared", "hin"),
        ("data/raw_pdfs/controlled_ocr_en_scan.pdf", 1, "shared", "eng"),
        ("data/raw_pdfs/controlled_ocr_hi_scan.pdf", 1, "shared", "hin"),
        ("data/matters/matter-a/petition.pdf", 1, "matter-a", "eng"),
        ("data/matters/matter-a/response_v1.pdf", 1, "matter-a", "eng"),
        ("data/matters/matter-a/response_v2.pdf", 1, "matter-a", "eng"),
        ("data/matters/matter-b/private_note.pdf", 1, "matter-b", "eng"),
        ("data/matters/matter-b/response.pdf", 1, "matter-b", "eng"),
    ]

    extracted = []
    seen_hashes = {}
    for rel, pg, owner, lang in targets:
        p = DATA_ROOT / rel
        if not p.exists():
            print(f"[MISSING] {p}")
            continue
        info = extract_page(p, pg, ocr_lang=lang)
        info["owner"] = owner
        info["entities"] = extract_entities(info["text"])
        extracted.append(info)
        seen_hashes[info["sha256"]] = rel
        print(f"[OK] {rel} (p.{pg}) | method={info['method']} | entities={len(info['entities'])}")

    # Duplicate check on Hindi duplicate PDF
    dup_path = DATA_ROOT / "data/raw_pdfs/statute_contract_source_hi_duplicate.pdf"
    dup_report = {}
    if dup_path.exists():
        dup_hash = sha256_file(dup_path)
        dup_report = {
            "duplicate_file": "data/raw_pdfs/statute_contract_source_hi_duplicate.pdf",
            "sha256": dup_hash,
            "is_duplicate": dup_hash in seen_hashes,
            "matched_original": seen_hashes.get(dup_hash),
        }
        print(f"[DUP CHECK] is_duplicate={dup_report['is_duplicate']} -> {dup_report['matched_original']}")

    # CER check against data/references/ocr_ground_truth.jsonl
    gt_path = DATA_ROOT / "data/references/ocr_ground_truth.jsonl"
    ocr_eval = []
    if gt_path.exists():
        gt_rows = [json.loads(line) for line in open(gt_path, encoding="utf-8") if line.strip()]
        by_file = {Path(x["file"]).name: x for x in extracted}
        for row in gt_rows:
            fname = Path(row.get("source_file", row.get("file", ""))).name
            ref_text = row.get("reference_text", row.get("text", ""))
            hyp_text = by_file.get(fname, {}).get("text", "")
            ocr_eval.append({
                "file": fname,
                "cer": cer_score(ref_text, hyp_text) if hyp_text else None,
                "ref_chars": len(ref_text),
            })

    with open(OUT_DIR / "task1_extracted.json", "w", encoding="utf-8") as f:
        json.dump(
            {"documents": extracted, "duplicate_check": dup_report, "ocr_eval": ocr_eval},
            f,
            ensure_ascii=False,
            indent=2,
        )

    # Chunk all 244 records in data/clean_corpus/documents.jsonl (exact offsets, no recleaning)
    corpus_path = DATA_ROOT / "data/clean_corpus/documents.jsonl"
    passages_out = OUT_DIR / "corpus_passages.jsonl"
    doc_count = 0
    word_count = 0
    passage_count = 0
    chunk_size = 1800
    overlap = 200

    with open(corpus_path, encoding="utf-8") as fin, open(passages_out, "w", encoding="utf-8") as fout:
        for line in fin:
            if not line.strip():
                continue
            rec = json.loads(line)
            doc_id = rec.get("document_id") or rec.get("id")
            text = rec.get("text", "")
            doc_count += 1
            word_count += len(text.split())
            start = 0
            idx = 0
            while start < len(text):
                end = min(start + chunk_size, len(text))
                chunk = text[start:end]
                fout.write(
                    json.dumps(
                        {
                            "passage_id": f"{doc_id}_p{idx}",
                            "document_id": doc_id,
                            "start_char": start,
                            "end_char": end,
                            "court": rec.get("court"),
                            "date": rec.get("date"),
                            "document_type": rec.get("document_type"),
                            "text": chunk,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                passage_count += 1
                idx += 1
                if end == len(text):
                    break
                start = end - overlap

    print(f"[CORPUS] docs={doc_count}, words={word_count}, passages={passage_count}")
    print(f"[SAVED] {OUT_DIR / 'task1_extracted.json'} and {passages_out}")


if __name__ == "__main__":
    run_task1()