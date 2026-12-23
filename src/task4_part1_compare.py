import json
import re
from collections import Counter
from pathlib import Path

from pypdf import PdfReader

MATTER_A_DIR = Path("data/matters/matter-a")
PETITION_PDF = MATTER_A_DIR / "petition.pdf"
RESPONSE_V1_PDF = MATTER_A_DIR / "response_v1.pdf"
RESPONSE_V2_PDF = MATTER_A_DIR / "response_v2.pdf"
CLAIMS_PATH = Path("data/references/claim_checks.jsonl")
OUT_PATH = Path("data_artifacts/task4_part1_report.json")
OUT_PATH.parent.mkdir(exist_ok=True)


def extract_pdf_pages(pdf_path: Path) -> list[dict]:
    if not pdf_path.exists():
        return []
    reader = PdfReader(str(pdf_path))
    pages = []
    for idx, page in enumerate(reader.pages, 1):
        txt = page.extract_text() or ""
        pages.append({"page": idx, "text": txt})
    return pages

def find_payment_sentence(pages: list[dict], speaker_label: str) -> dict:
    """Dynamically extract payment status, INR amount, and payment date from PDF text."""
    amount_pat = re.compile(r"INR\s*[\d,]+", re.IGNORECASE)
    date_pat = re.compile(
        r"\b(\d{1,2}\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{4})\b",
        re.IGNORECASE,
    )
    status_pat = re.compile(
        r"\b(partially\s+paid|fully\s+paid|unpaid|received\s+only|paid\s+in\s+full|paid)\b",
        re.IGNORECASE,
    )

    candidates = []
    for p in pages:
        clean_page = p["text"].replace("\n", " ")
        sentences = re.split(r"(?<=[.!?])\s+", clean_page)
        for s in sentences:
            s_clean = s.strip()
            if not amount_pat.search(s_clean):
                continue
            sl = s_clean.lower()
            score = 0
            if "received only" in sl or "partially paid" in sl or "fully paid" in sl or "paid in full" in sl:
                score += 4
            if "received" in sl or "paid" in sl or "payment" in sl:
                score += 2
            if date_pat.search(s_clean):
                score += 2
            if "total" in sl or "contract value" in sl or "invoice" in sl:
                score -= 2
            if score > 0:
                candidates.append((score, p["page"], clean_page.find(s_clean), s_clean))

    candidates.sort(key=lambda x: x[0], reverse=True)
    if candidates:
        _, best_page, best_start, best_sentence = candidates[0]
    else:
        best_page, best_start, best_sentence = 1, 0, ""

    amt_m = amount_pat.search(best_sentence)
    date_m = date_pat.search(best_sentence)
    stat_m = status_pat.search(best_sentence)

    raw_status = stat_m.group(1).lower() if stat_m else "not stated"
    if "partial" in raw_status or "received only" in raw_status:
        status = "partially paid"
    elif "full" in raw_status or raw_status == "paid":
        status = "fully paid"
    else:
        status = raw_status

    return {
        "speaker": speaker_label,
        "status": status,
        "amount": amt_m.group(0).replace("  ", " ") if amt_m else "missing",
        "date": date_m.group(1) if date_m else "missing",
        "exact_sentence": best_sentence,
        "page": best_page,
        "offset_start": max(0, best_start),
    }


def norm_num(s: str) -> str:
    return re.sub(r"[^\d]", "", s)


def check_claim(claim_row: dict, active_matter: str = "matter-a") -> dict:
    """Content-aware citation checker returning supported / unsupported / needs_review."""
    if claim_row.get("matter_id") not in {active_matter, "shared", None}:
        return {
            "decision": "unsupported",
            "reason": f"Access blocked: citation belongs to {claim_row.get('matter_id')}, not active {active_matter}.",
        }

    claim = claim_row.get("claim", "")
    ev = claim_row.get("cited_evidence", {})
    ev_text = ev.get("exact_text", "")
    cl = claim.lower()
    el = ev_text.lower()

    if not ev_text.strip():
        return {"decision": "needs_review", "reason": "No cited passage text available."}

    # 1. Check wrong attribution (e.g., "the court found" vs "the petitioner says")
    if ("court found" in cl or "court held" in cl) and not ("court found" in el or "court held" in el):
        if any(k in el for k in ("petitioner says", "respondent says", "reply says", "asserts")):
            return {
                "decision": "unsupported",
                "reason": "Attribution mismatch: cited text is a party assertion, not a court finding.",
            }

    # 2. Check INR amounts match
    c_amts = [norm_num(a) for a in re.findall(r"INR\s*[\d,]+", claim, re.IGNORECASE)]
    e_amts = [norm_num(a) for a in re.findall(r"INR\s*[\d,]+", ev_text, re.IGNORECASE)]
    if c_amts:
        if not e_amts:
            return {"decision": "unsupported", "reason": "Claim cites an INR amount not present in the evidence."}
        if any(a not in e_amts for a in c_amts):
            return {
                "decision": "unsupported",
                "reason": f"Amount mismatch: claim states {c_amts}, evidence states {e_amts}.",
            }

    # 3. Check dates match (catches C03 vs C04 counterfactual: 28 March vs 30 March)
    date_pat = re.compile(
        r"\b(\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{4})\b",
        re.IGNORECASE,
    )
    c_dates = [d.lower() for d in date_pat.findall(claim)]
    e_dates = [d.lower() for d in date_pat.findall(ev_text)]
    if c_dates:
        if not e_dates:
            return {"decision": "unsupported", "reason": "Claim states a date not found in the cited evidence."}
        if any(d not in e_dates for d in c_dates):
            return {
                "decision": "unsupported",
                "reason": f"Date mismatch: claim states {c_dates}, cited evidence states {e_dates}.",
            }

    # 4. General lexical overlap check for remaining claims
    c_words = set(re.findall(r"[a-z]{4,}", cl)) - {"that", "this", "with", "from", "were", "says", "states"}
    e_words = set(re.findall(r"[a-z]{4,}", el))
    overlap = len(c_words & e_words) / max(1, len(c_words))

    if overlap >= 0.45:
        return {"decision": "supported", "reason": f"Cited passage backs the claim (keyword overlap {overlap:.2f})."}
    if overlap >= 0.25:
        return {"decision": "needs_review", "reason": f"Partial match (overlap {overlap:.2f}); manual legal review needed."}
    return {"decision": "unsupported", "reason": f"Insufficient support in cited passage (overlap {overlap:.2f})."}


def map_ref_to_coarse(ref_status: str) -> str:
    rs = (ref_status or "").lower()
    if rs.startswith("supported"):
        return "supported"
    if rs.startswith("unsupported"):
        return "unsupported"
    return "needs_review"


def main():
    pet_pages = extract_pdf_pages(PETITION_PDF)
    rep_pages = extract_pdf_pages(RESPONSE_V1_PDF)

    pet_info = find_payment_sentence(pet_pages, "Petitioner (Party assertion — not a court finding)")
    rep_info = find_payment_sentence(rep_pages, "Respondent (Party assertion — not a court finding)")

    disagreements = {
        "status_disagrees": pet_info["status"] != rep_info["status"],
        "amount_disagrees": pet_info["amount"] != rep_info["amount"],
        "date_disagrees": pet_info["date"] != rep_info["date"],
    }

    print("[DYNAMIC COMPARISON — matter-a]")
    print(f"  Petition:    status={pet_info['status']} | amount={pet_info['amount']} | date={pet_info['date']}")
    print(f"  Response v1: status={rep_info['status']} | amount={rep_info['amount']} | date={rep_info['date']}")
    print(f"  Disagreements: {disagreements}")

    claims_out = []
    correct = 0
    false_accepts = 0
    decision_counts = Counter()

    with open(CLAIMS_PATH, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            res = check_claim(row, active_matter="matter-a")
            expected_coarse = map_ref_to_coarse(row.get("reference_status", ""))
            is_correct = res["decision"] == expected_coarse
            if is_correct:
                correct += 1
            if res["decision"] == "supported" and expected_coarse == "unsupported":
                false_accepts += 1
            decision_counts[res["decision"]] += 1

            claims_out.append({
                "claim_id": row["claim_id"],
                "counterfactual_of": row.get("counterfactual_of"),
                "claim": row["claim"],
                "cited_file": row.get("cited_evidence", {}).get("source_file"),
                "cited_text": row.get("cited_evidence", {}).get("exact_text"),
                "predicted": res["decision"],
                "expected_raw": row.get("reference_status"),
                "expected_coarse": expected_coarse,
                "correct": is_correct,
                "reason": res["reason"],
            })

    total = len(claims_out)
    acc = round(correct / max(1, total), 4)
    print(f"\n[CLAIM CHECKS C01–C09] total={total} | accuracy={acc:.4f} ({correct}/{total}) | false_accepts={false_accepts}")
    print(f"  Decision counts: {dict(decision_counts)}")
    for c in claims_out:
        flag = "OK" if c["correct"] else "MISS"
        print(f"  [{flag:4s}] {c['claim_id']}: pred={c['predicted']:12s} | exp={c['expected_coarse']:12s} | {c['reason']}")

    report = {
        "comparison": {
            "petition": pet_info,
            "response_v1": rep_info,
            "disagreements": disagreements,
        },
        "claim_checks": {
            "total": total,
            "correct": correct,
            "accuracy": acc,
            "false_accepts": false_accepts,
            "decision_counts": dict(decision_counts),
            "items": claims_out,
        },
    }
    OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[SAVED] {OUT_PATH}")


if __name__ == "__main__":
    main()