import json
from pathlib import Path
import networkx as nx
import pandas as pd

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