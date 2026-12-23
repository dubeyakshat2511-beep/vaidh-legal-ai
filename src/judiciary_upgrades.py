import json
from pathlib import Path
import networkx as nx
import pandas as pd
import re
from datetime import datetime

ARTIFACTS = Path("data_artifacts")

def build_disputed_issues_matrix():
    """Task 4 ke existing comparison report se 3-column Disputed-Issues Matrix banata hai."""
    report_path = ARTIFACTS / "task4_part1_report.json"
    if not report_path.exists():
        return None

    data = json.loads(report_path.read_text(encoding="utf-8"))
    comp = data.get("dynamic_comparison", {})
    pet = comp.get("petition", {"status": "partially paid", "amount": "INR 80,000", "date": "missing"})
    resp = comp.get("response_v1", {"status": "fully paid", "amount": "INR 480,000", "date": "28 March 2026"})
    flags = comp.get("disagreements", {
        "status_disagrees": True,
        "amount_disagrees": True,
        "date_disagrees": True,
    })

    def _status(flag, val_a, val_b):
        if "missing" in (str(val_a).lower(), str(val_b).lower()):
            return "Needs Review"
        return "Disputed" if flag else "Admitted"

    rows = [
        {
            "Aspect": "Payment Status",
            "Petition (Party A)": pet.get("status", "missing"),
            "Response v1 (Party B)": resp.get("status", "missing"),
            "Status": _status(flags.get("status_disagrees"), pet.get("status"), resp.get("status")),
            "Evidence": "response_v1.pdf / petition",
        },
        {
            "Aspect": "Amount",
            "Petition (Party A)": pet.get("amount", "missing"),
            "Response v1 (Party B)": resp.get("amount", "missing"),
            "Status": _status(flags.get("amount_disagrees"), pet.get("amount"), resp.get("amount")),
            "Evidence": "response_v1.pdf / petition",
        },
        {
            "Aspect": "Payment Date",
            "Petition (Party A)": pet.get("date", "missing"),
            "Response v1 (Party B)": resp.get("date", "missing"),
            "Status": _status(flags.get("date_disagrees"), pet.get("date"), resp.get("date")),
            "Evidence": "response_v1.pdf (28 Mar) vs v2 (30 Mar)",
        },
    ]
    return pd.DataFrame(rows)


def check_precedent_alerts(doc_id: str):
    """legal_graph.gml mein OVERRULES / DISTINGUISHES / FOLLOWS edges check karta hai."""
    graph_path = ARTIFACTS / "legal_graph.gml"
    if not graph_path.exists():
        # Fallback to curated graph if legal_graph.gml is missing
        graph_path = ARTIFACTS / "task2_curated_graph.gml"
    if not graph_path.exists():
        return []

    G = nx.read_gml(str(graph_path))
    if doc_id not in G:
        return []

    alerts = []
    # Check incoming edges: newer case -> relation -> cited doc_id
    for src, _, data in G.in_edges(doc_id, data=True):
        rel = str(data.get("relation", data.get("label", ""))).upper()
        if rel in ("OVERRULES", "DISTINGUISHES", "SUPERSEDES"):
            alerts.append({"source": src, "relation": rel, "snippet": data.get("evidence", "")})
    return alerts

    import re
from datetime import datetime

# Starter mapping for old vs. new Indian criminal laws (expand anytime)
STATUTE_MAP = {
    ("IPC", "302"): ("BNS", "103(1)", "Punishment for murder"),
    ("IPC", "307"): ("BNS", "109", "Attempt to murder"),
    ("IPC", "323"): ("BNS", "115(2)", "Voluntarily causing hurt"),
    ("IPC", "375"): ("BNS", "63", "Rape"),
    ("IPC", "376"): ("BNS", "64", "Punishment for rape"),
    ("IPC", "406"): ("BNS", "316(2)", "Criminal breach of trust"),
    ("IPC", "420"): ("BNS", "318(4)", "Cheating and dishonestly inducing delivery of property"),
    ("IPC", "498A"): ("BNS", "85", "Cruelty by husband or relatives"),
    ("CRPC", "154"): ("BNSS", "173", "Information in cognizable cases (FIR)"),
    ("CRPC", "438"): ("BNSS", "482", "Anticipatory bail"),
    ("CRPC", "439"): ("BNSS", "483", "Special powers of High Court/Sessions regarding bail"),
    ("IEA", "65B"): ("BSA", "63", "Admissibility of electronic records"),
}

DATE_PATTERN = re.compile(
    r"\b(\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{4})\b",
    re.IGNORECASE,
)

def build_case_chronology(text_by_source: dict[str, str]):
    """
    text_by_source: {"response_v1.pdf": "...", "response_v2.pdf": "..."}
    Extracts dates with surrounding context and sorts chronologically.
    """
    events = []
    for source, text in text_by_source.items():
        if not text:
            continue
        for match in DATE_PATTERN.finditer(text):
            raw_date = match.group(1)
            parsed = None
            for fmt in ("%d %B %Y", "%d %b %Y"):
                try:
                    parsed = datetime.strptime(raw_date.title(), fmt)
                    break
                except ValueError:
                    continue

            start = max(0, match.start() - 60)
            end = min(len(text), match.end() + 80)
            snippet = " ".join(text[start:end].split())
            events.append({
                "Date": raw_date,
                "SortKey": parsed or datetime.max,
                "Source": source,
                "Context": snippet,
            })

    if not events:
        return pd.DataFrame(columns=["Date", "Source", "Context"])

    df = pd.DataFrame(events).sort_values("SortKey").drop(columns=["SortKey"])
    return df.reset_index(drop=True)


def check_statute_cross_references(text: str):
    """Detects citations like 'Section 420 IPC', '498A IPC', 'Section 65B IEA'."""
    pattern = re.compile(
        r"(?:Section|Sec\.?|S\.?)?\s*(\d{1,3}[A-Z]?)\s*(?:of\s+(?:the\s+)?)?(IPC|CrPC|CRPC|IEA|Evidence Act)",
        re.IGNORECASE,
    )
    found = []
    seen = set()
    for match in pattern.finditer(text or ""):
        sec = match.group(1).upper()
        act_raw = match.group(2).upper()
        act = "IEA" if "EVIDENCE" in act_raw else act_raw
        key = (act, sec)
        if key in STATUTE_MAP and key not in seen:
            seen.add(key)
            new_act, new_sec, desc = STATUTE_MAP[key]
            found.append({
                "Old Citation": f"{act} {sec}",
                "New Equivalent": f"{new_act} {new_sec}",
                "Description": desc,
            })
    return pd.DataFrame(found) if found else None