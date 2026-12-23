import json
import re
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.pipeline import Pipeline

TRAIN_PATH = Path("data/meetings/train.jsonl")
DEV_PATH = Path("data/meetings/dev.jsonl")
EVAL_PATH = Path("data/meetings/public_eval.jsonl")
MODEL_PATH = Path("data_artifacts/meeting_role_model.joblib")
REPORT_PATH = Path("data_artifacts/task4_part2_report.json")
REPORT_PATH.parent.mkdir(exist_ok=True)

ROLES = [
    "FACT",
    "LEGAL_REFERENCE",
    "LEGAL_INTERPRETATION",
    "DOCUMENT_STATUS",
    "ACTION_ITEM",
    "DECISION",
    "RECOMMENDATION",
    "OPEN_QUESTION",
    "RISK",
    "SCHEDULED_EVENT",
    "DEADLINE",
    "OTHER",
]


def load_spans(jsonl_path: Path, exclude_files: set[str] | None = None) -> list[dict]:
    """Load spans with surrounding context (prev + current + next turn text)."""
    rows = []
    if not jsonl_path.exists():
        return rows
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            meeting = json.loads(line)
            src = meeting.get("source_file", "")
            if exclude_files and any(ex in src for ex in exclude_files):
                continue
            spans = meeting.get("spans", [])
            for i, sp in enumerate(spans):
                prev_txt = spans[i - 1]["text"][:100] if i > 0 else ""
                next_txt = spans[i + 1]["text"][:100] if i + 1 < len(spans) else ""
                ctx_text = f"PREV: {prev_txt} | SPEAKER: {sp.get('speaker', '')} | TEXT: {sp.get('text', '')} | NEXT: {next_txt}"
                rows.append({
                    "meeting_id": meeting.get("meeting_id"),
                    "source_file": src,
                    "turn_id": sp.get("turn_id"),
                    "span_id": sp.get("span_id"),
                    "speaker": sp.get("speaker", ""),
                    "text": sp.get("text", ""),
                    "ctx_text": ctx_text,
                    "label": sp.get("label", "OTHER"),
                })
    return rows


def extract_deadline(text: str) -> str:
    m = re.search(
        r"\b(by\s+\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{4}|\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{4})\b",
        text,
        re.IGNORECASE,
    )
    return m.group(1) if m else "not stated"


def extract_owner(text: str, speaker: str) -> str:
    tl = text.lower()
    if tl.startswith("i will ") or tl.startswith("i accept "):
        return speaker if speaker else "not stated"
    m = re.match(r"^([A-Z][a-z]+),\s+please\b", text)
    if m:
        return m.group(1)
    if "no person" in tl or "not assigned" in tl or "leave those fields empty" in tl:
        return "not stated"
    return "not stated"


def build_client_a_minutes(eval_rows: list[dict], preds: list[str]) -> dict:
    """Generate grounded structured minutes for client_a_meeting.txt from predicted roles."""
    client_rows = [
        (r, p) for r, p in zip(eval_rows, preds)
        if "client_a_meeting" in r.get("source_file", "").lower() or "client-a" in r.get("meeting_id", "").lower()
    ]
    if not client_rows:
        # Fallback to first eval meeting if filename differs
        first_mid = eval_rows[0]["meeting_id"] if eval_rows else ""
        client_rows = [(r, p) for r, p in zip(eval_rows, preds) if r["meeting_id"] == first_mid]

    minutes = {
        "meeting_source": client_rows[0][0]["source_file"] if client_rows else "missing",
        "key_facts": [],
        "decisions": [],
        "required_documents": [],
        "pending_actions": [],
        "risks": [],
        "important_dates": [],
    }

    for r, role in client_rows:
        entry = {
            "turn_id": r["turn_id"],
            "speaker": r["speaker"],
            "predicted_role": role,
            "supporting_passage": r["text"],
        }
        if role == "FACT":
            minutes["key_facts"].append(entry)
        elif role == "DECISION":
            tl = r["text"].lower()
            entry["status"] = "cancelled/deferred" if any(k in tl for k in ("not approving", "cancelled", "leave undecided")) else "active"
            minutes["decisions"].append(entry)
        elif role == "DOCUMENT_STATUS":
            minutes["required_documents"].append(entry)
        elif role == "ACTION_ITEM":
            entry["owner"] = extract_owner(r["text"], r["speaker"])
            entry["deadline"] = extract_deadline(r["text"])
            minutes["pending_actions"].append(entry)
        elif role == "RISK":
            minutes["risks"].append(entry)
        elif role in {"DEADLINE", "SCHEDULED_EVENT"}:
            entry["date_found"] = extract_deadline(r["text"])
            minutes["important_dates"].append(entry)

    return minutes


def main():
    # Strictly exclude client_a_meeting.txt from training
    train_rows = load_spans(TRAIN_PATH, exclude_files={"client_a_meeting.txt"})
    dev_rows = load_spans(DEV_PATH, exclude_files={"client_a_meeting.txt"})
    eval_rows = load_spans(EVAL_PATH)

    print(f"[DATA] train_spans={len(train_rows)} | dev_spans={len(dev_rows)} | public_eval_spans={len(eval_rows)}")

    X_tr = [r["ctx_text"] for r in train_rows]
    y_tr = [r["label"] for r in train_rows]
    X_dv = [r["ctx_text"] for r in dev_rows]
    y_dv = [r["label"] for r in dev_rows]
    X_ev = [r["ctx_text"] for r in eval_rows]
    y_ev = [r["label"] for r in eval_rows]

    # 1. Initial (untrained / random-head baseline) on public_eval
    rng = np.random.default_rng(42)
    init_preds = list(rng.choice(ROLES, size=len(y_ev)))
    init_macro_f1 = round(float(f1_score(y_ev, init_preds, labels=ROLES, average="macro", zero_division=0)), 4)

    # 2. Tune regularization on dev.jsonl (train only on train.jsonl)
    best_c, best_dev_f1 = 1.0, -1.0
    for c_val in [0.5, 1.0, 2.0, 4.0]:
        pipe = Pipeline([
            ("tfidf", TfidfVectorizer(max_features=12000, ngram_range=(1, 2), sublinear_tf=True)),
            ("clf", LogisticRegression(C=c_val, max_iter=1000, class_weight="balanced", random_state=42)),
        ])
        pipe.fit(X_tr, y_tr)
        dv_preds = pipe.predict(X_dv)
        dv_f1 = f1_score(y_dv, dv_preds, labels=ROLES, average="macro", zero_division=0)
        if dv_f1 > best_dev_f1:
            best_dev_f1 = dv_f1
            best_c = c_val

    print(f"[DEV TUNING] best C={best_c} | dev Macro-F1={best_dev_f1:.4f}")

    # 3. Fit final fine-tuned model on train_rows with dev-selected C and save
    final_model = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=12000, ngram_range=(1, 2), sublinear_tf=True)),
        ("clf", LogisticRegression(C=best_c, max_iter=1000, class_weight="balanced", random_state=42)),
    ])
    final_model.fit(X_tr, y_tr)
    joblib.dump({"model": final_model, "roles": ROLES, "best_c": best_c}, MODEL_PATH)

    # 4. Evaluate on held-out public_eval.jsonl
    ev_preds = list(final_model.predict(X_ev))
    ft_macro_f1 = round(float(f1_score(y_ev, ev_preds, labels=ROLES, average="macro", zero_division=0)), 4)
    per_class = classification_report(y_ev, ev_preds, labels=ROLES, output_dict=True, zero_division=0)

    print(f"\n[PUBLIC EVAL — 10 MEETINGS, {len(y_ev)} SPANS]")
    print(f"  Initial Baseline Macro-F1: {init_macro_f1:.4f}")
    print(f"  Fine-Tuned Model Macro-F1: {ft_macro_f1:.4f}")
    print(f"[SAVED MODEL] {MODEL_PATH}")

    # 5. Build grounded minutes for Client A
    client_a_minutes = build_client_a_minutes(eval_rows, ev_preds)
    print(
        f"\n[CLIENT A MINUTES] facts={len(client_a_minutes['key_facts'])} | "
        f"decisions={len(client_a_minutes['decisions'])} | "
        f"actions={len(client_a_minutes['pending_actions'])} | "
        f"risks={len(client_a_minutes['risks'])}"
    )

    report = {
        "data_counts": {
            "train_spans": len(train_rows),
            "dev_spans": len(dev_rows),
            "public_eval_spans": len(eval_rows),
        },
        "best_c_on_dev": best_c,
        "dev_macro_f1": round(float(best_dev_f1), 4),
        "initial_macro_f1": init_macro_f1,
        "finetuned_macro_f1": ft_macro_f1,
        "per_class_report": per_class,
        "model_checkpoint": str(MODEL_PATH),
        "client_a_minutes": client_a_minutes,
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[SAVED] {REPORT_PATH}")


if __name__ == "__main__":
    main()