import streamlit as st
from src.ui_theme import inject_hologram_css, show_hologram_intro

inject_hologram_css()
if show_hologram_intro():
    st.stop()


import streamlit.components.v1 as components
from src.graph_ui import (
    load_graph,
    render_interactive_graph,
    make_relevancy_chart,
    make_similarity_heatmap,
)

from src.ui_theme import inject_hologram_css, show_hologram_intro

inject_hologram_css()
if show_hologram_intro():
    st.stop()

import json
import sys
from pathlib import Path

import networkx as nx
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))
import task2_search as t2
import task5_dependability as t5

st.set_page_config(page_title="Vaidh — Local Legal AI", page_icon="⚖️", layout="wide")

EXTRACTED_PATH = Path("data_artifacts/task1_extracted.json")
GRAPH_PATH = Path("data_artifacts/legal_graph.gml")
EVAL_REPORT_PATH = Path("data_artifacts/task2_eval_report.json")
GRAPH_REPORT_PATH = Path("data_artifacts/task2_part2_graph.json")
TASK3_REPORT_PATH = Path("data_artifacts/task3_reranker_report.json")
TASK3_PAIRS_PATH = Path("data_artifacts/task3_train_pairs.jsonl")
TASK4_P1_PATH = Path("data_artifacts/task4_part1_report.json")
TASK4_P2_PATH = Path("data_artifacts/task4_part2_report.json")
TASK5_REPORT_PATH = Path("data_artifacts/task5_dependability_report.json")

VERSION_MAP = {
    "response_v1.pdf": {
        "version": "v1 (Superseded)",
        "newer_doc": "response_v2.pdf",
        "owner": "matter-a",
    },
    "response_v2.pdf": {
        "version": "v2 (Latest)",
        "newer_doc": None,
        "owner": "matter-a",
    },
}


@st.cache_resource
def load_search_engine():
    records = t2.load_all_passages()
    bm25 = t2.build_bm25_index(records)
    G = nx.read_gml(GRAPH_PATH) if GRAPH_PATH.exists() else None
    return records, bm25, G


@st.cache_data
def load_json(path: Path):
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data
def load_jsonl(path: Path):
    if not path.exists():
        return []
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


records, bm25, G = load_search_engine()
extracted_data = load_json(EXTRACTED_PATH) or {}
extracted_docs = extracted_data.get("documents", [])
eval_report = load_json(EVAL_REPORT_PATH)
graph_report = load_json(GRAPH_REPORT_PATH)
task3_report = load_json(TASK3_REPORT_PATH)
task3_pairs = load_jsonl(TASK3_PAIRS_PATH)
t4_p1 = load_json(TASK4_P1_PATH)
t4_p2 = load_json(TASK4_P2_PATH)
t5_report = load_json(TASK5_REPORT_PATH)

# --- Sidebar ---
st.sidebar.title("⚖️ Vaidh Local AI")
active_matter = st.sidebar.selectbox(
    "Active Client Matter (Isolation Filter)",
    options=["matter-a", "matter-b"],
    index=0,
)
st.sidebar.caption(
    f"Allowed owners: `shared` + `{active_matter}`\n\n"
    "Other clients' private files, transcripts, minutes, and cached outputs are blocked at the Python retrieval layer."
)
st.sidebar.divider()
st.sidebar.metric("Indexed Passages (Task 1+2)", len(records))
if eval_report:
    st.sidebar.metric(
        "Public Corpus Coverage",
        f"{eval_report['corpus_records']} docs / {eval_report['corpus_words']:,} words",
    )
if G is not None:
    st.sidebar.metric("Graph Nodes / Edges", f"{G.number_of_nodes()} / {G.number_of_edges()}")
if task3_report:
    st.sidebar.metric("Task 3 Selected Model", task3_report["selected_model"].upper())
if t4_p2:
    st.sidebar.metric("Task 4 Meeting Macro-F1", f"{t4_p2['finetuned_macro_f1']:.4f}")
if t5_report:
    st.sidebar.metric(
        "Task 5 Cached Speedup",
        f"{t5_report['benchmark_after']['avg_ms_per_request']} ms/req",
    )

# --- Main Tabs ---
tab_search, tab_eval, tab_t3, tab_t4, tab_t5, tab_docs, tab_versions, tab_judiciary = st.tabs([
    "🔍 Search & Citations",
    "📊 Eval & GraphRAG (Task 2)",
    "🤖 Reranker (Task 3)",
    "⚖️ Review & Minutes (Task 4)",
    "🛡️ Dependability (Task 5)",
    "📄 Extracted Docs (Task 1)",
    "🕒 Old Link & Version Check (v1 → v2)",
    "Judiciary Upgrades"
])

# === TAB 1: BM25 Search ===
with tab_search:
    st.subheader(f"Search Legal Corpus & `{active_matter}` Files")
    c_q, c_btn = st.columns([4, 1])
    with c_btn:
        use_petition = st.button("Load Petition Q10", use_container_width=True)
    default_q = (
        "Can a contractor claim unpaid money if they dispute the no-dues certificate they signed?"
        if use_petition
        else "Section 73 breach of contract damages"
    )
    with c_q:
        query = st.text_input(
            "Enter legal query",
            value=default_q,
            placeholder="e.g., MALABAR TRADING private note, or Section 73 penalty...",
        )
    top_k = st.slider("Top results", min_value=1, max_value=10, value=5)

    if query.strip():
        hits = t2.search_bm25(query, records, bm25, active_matter=active_matter, top_k=top_k)
        if not hits:
            st.info("No matching passages found in allowed scope.")
        else:
            st.success(
                f"Found {len(hits)} hits in **{hits[0]['latency_ms']} ms** "
                f"(strictly scoped to `shared` + `{active_matter}`)"
            )
            for i, h in enumerate(hits, 1):
                with st.container(border=True):
                    st.markdown(
                        f"**{i}. `{h['document_id']}`**  \n"
                        f"Owner: `{h['owner']}` | Score: `{h['score']}` | "
                        f"Offsets: `{h['start_char']}–{h['end_char']}`"
                    )
                    if "response_v1.pdf" in h["document_id"]:
                        st.warning(
                            "⚠️ **Viewing original version (`response_v1.pdf`).** "
                            "A newer corrected copy (`response_v2.pdf`) is available."
                        )
                    st.write(h["snippet"] + "...")

# === TAB 2: Eval & GraphRAG ===
with tab_eval:
    st.subheader("Part 1 — Sparse vs Dense vs Hybrid Evaluation (Q01–Q10)")
    if eval_report:
        st.caption(
            f"Full-corpus coverage: **{eval_report['corpus_records']} records / "
            f"{eval_report['corpus_words']:,} words**"
        )
        rows = [
            {"Method": m.upper(), "Recall@5": v["recall_at_5"], "MRR@5": v["mrr_at_5"]}
            for m, v in eval_report.get("methods", {}).items()
        ]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    else:
        st.info("Run `python src/task2_part1_eval.py` to generate evaluation scores.")

    st.divider()
    st.subheader("Part 2 — Curated GraphRAG: Graph OFF vs ON")
    if graph_report:
        st.caption(
            f"Curated set: **{len(graph_report['curated_doc_ids'])} public records** | "
            f"Graph: **{graph_report['graph_nodes']} nodes / {graph_report['graph_edges']} edges**"
        )
        with st.expander("View curated document IDs"):
            st.write(graph_report["curated_doc_ids"])

        graph_enabled = st.toggle("Enable GraphRAG evidence view (Graph ON)", value=True)
        for item in graph_report.get("comparison", []):
            qid = item["query_id"]
            g_off = item["graph_off"]
            g_on = item["graph_on"]
            with st.container(border=True):
                st.markdown(f"**{qid}:** {item['question']}")
                st.caption(f"Filters: `{item['filters']}`")
                if not graph_enabled:
                    st.write(
                        f"**Graph OFF** — Recall@5: `{g_off['recall_at_5']}` | "
                        f"MRR@5: `{g_off['mrr_at_5']}` | Top 5: `{g_off['top_5']}`"
                    )
                else:
                    st.write(
                        f"**Graph ON** — Recall@5: `{g_on['recall_at_5']}` | "
                        f"MRR@5: `{g_on['mrr_at_5']}` | Top 5: `{g_on['top_5']}`"
                    )
                    paths = item.get("paths_examined", [])
                    if paths:
                        st.markdown(f"**Examined Path:** `{paths[0]['path']}`")
                        with st.expander("Supporting text for links"):
                            st.markdown(f"**Link 1 support:** {paths[0]['edge_1_support']}")
                            st.markdown(f"**Link 2 support:** {paths[0]['edge_2_support']}")
                    else:
                        st.info("Graph added no new passages for this query.")
    else:
        st.info("Run `python src/task2_part2_graph.py` to generate GraphRAG comparison.")

        G = load_graph()
    if G is None:
        st.warning("Graph file not found in data_artifacts/. Run task2_part2_graph.py first.")
    else:
        col_graph, col_info = st.columns([3, 1.2])

        with col_graph:
            html = render_interactive_graph(G, height_px=420)
            components.html(html, height=430, scrolling=False)

        with col_info:
            st.markdown(f"### {G.number_of_nodes()} Nodes | {G.number_of_edges()} Edges")
            st.caption(
                "Interactive Knowledge Graph built from your local legal corpus. "
                "Drag nodes to inspect connections, scroll to zoom, and hover for degree & type."
            )
            top_n = sorted(G.degree(), key=lambda x: x[1], reverse=True)[:5]
            st.markdown("**Most Connected Nodes:**")
            for name, deg in top_n:
                st.write(f"- `{name}` ({deg})")

        col_line, col_heat = st.columns(2)
        with col_line:
            st.plotly_chart(make_relevancy_chart(), use_container_width=True)
        with col_heat:
            st.plotly_chart(make_similarity_heatmap(G), use_container_width=True)

       
# === TAB 3: Task 3 Reranker ===
with tab_t3:
    st.subheader("Task 3 — Reranker Training, Ablation & Public Evaluation")
    if task3_report:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Pairs", task3_report["total_pairs"])
        c2.metric("Train Pairs", task3_report["train_pairs"])
        c3.metric("Held-Out Val Pairs", task3_report["val_pairs"])
        c4.metric("Selected (by Val MRR@5)", task3_report["selected_model"].upper())

        st.markdown("#### 1. Validation Ablation (Held-Out Case Families)")
        val_rows = [
            {
                "Configuration": "Config A (Lexical only)",
                "Val MRR@5": task3_report["validation"]["config_a"]["mrr_at_5"],
                "Val Accuracy": task3_report["validation"]["config_a"]["accuracy"],
            },
            {
                "Configuration": "Config B (Lexical + TF-IDF Cosine)",
                "Val MRR@5": task3_report["validation"]["config_b"]["mrr_at_5"],
                "Val Accuracy": task3_report["validation"]["config_b"]["accuracy"],
            },
        ]
        st.dataframe(pd.DataFrame(val_rows), use_container_width=True, hide_index=True)

        st.markdown("#### 2. Public Eval — Shared Hybrid Top-20 Candidate Pool (Q01–Q10)")
        pe = task3_report["public_eval_top20_rerank"]
        pub_rows = [
            {"System": "Hybrid Original", "Recall@5": pe["hybrid_original"]["recall_at_5"], "MRR@5": pe["hybrid_original"]["mrr_at_5"]},
            {"System": "Hybrid + Config A (Frozen)", "Recall@5": pe["config_a"]["recall_at_5"], "MRR@5": pe["config_a"]["mrr_at_5"]},
            {"System": "Hybrid + Config B (Frozen, Selected)", "Recall@5": pe["config_b"]["recall_at_5"], "MRR@5": pe["config_b"]["mrr_at_5"]},
        ]
        st.dataframe(pd.DataFrame(pub_rows), use_container_width=True, hide_index=True)

        st.warning(
            "**Error / Limitation Analysis:** Both frozen rerankers scored lower than Hybrid Original on Q01–Q10 "
            "due to snippet mismatch: models trained on 450-char body passages, while Hybrid top-20 supplied `text[:280]` headers."
        )
        st.markdown(f"**Frozen Checkpoints:** `{', '.join(task3_report['checkpoints'])}`")

        with st.expander("View Per-Query Reranked Orders (Q01–Q10)"):
            st.dataframe(pd.DataFrame(task3_report["per_query"]), use_container_width=True, hide_index=True)

        if task3_pairs:
            with st.expander(f"Inspect Checked Training Pairs ({len(task3_pairs)} rows)"):
                st.dataframe(
                    pd.DataFrame(task3_pairs)[["question_id", "split", "case_family_id", "label", "pair_type", "document_id", "reason"]],
                    use_container_width=True,
                    hide_index=True,
                )
    else:
        st.info("Run `python src/task3_train_reranker.py` to generate Task 3 reranker evidence.")

# === TAB 4: Task 4 Review & Minutes ===
with tab_t4:
    st.subheader("Part 1 — Client A Written Accounts Comparison & Claim Checks")
    if t4_p1:
        comp = t4_p1["comparison"]
        pet = comp["petition"]
        rep = comp["response_v1"]
        dis = comp["disagreements"]

        cmp_df = pd.DataFrame([
            {
                "Field": "Payment Status",
                "Petition (matter-a)": pet["status"],
                "Response v1 (matter-a)": rep["status"],
                "Disagreement?": "⚠️ YES" if dis["status_disagrees"] else "No",
            },
            {
                "Field": "Amount Received / Paid",
                "Petition (matter-a)": pet["amount"],
                "Response v1 (matter-a)": rep["amount"],
                "Disagreement?": "⚠️ YES" if dis["amount_disagrees"] else "No",
            },
            {
                "Field": "Date of Payment",
                "Petition (matter-a)": pet["date"],
                "Response v1 (matter-a)": rep["date"],
                "Disagreement?": "⚠️ YES" if dis["date_disagrees"] else "No",
            },
        ])
        st.dataframe(cmp_df, use_container_width=True, hide_index=True)

        c1, c2 = st.columns(2)
        with c1:
            with st.expander("Evidence — Petition Payment Sentence"):
                st.caption(f"Speaker: {pet['speaker']} | Page {pet['page']} | Offset {pet['offset_start']}")
                st.write(pet["exact_sentence"])
        with c2:
            with st.expander("Evidence — Response v1 Payment Sentence"):
                st.caption(f"Speaker: {rep['speaker']} | Page {rep['page']} | Offset {rep['offset_start']}")
                st.write(rep["exact_sentence"])

        cc = t4_p1["claim_checks"]
        m1, m2, m3 = st.columns(3)
        m1.metric("Claim Check Accuracy (C01–C09)", f"{cc['accuracy']:.4f} ({cc['correct']}/{cc['total']})")
        m2.metric("False Accepts", cc["false_accepts"])
        m3.metric("Decision Counts", str(cc["decision_counts"]))

        with st.expander("View All 9 Claim Checks (incl. C03 vs C04 Counterfactual)"):
            st.dataframe(
                pd.DataFrame(cc["items"])[["claim_id", "counterfactual_of", "predicted", "expected_coarse", "correct", "reason"]],
                use_container_width=True,
                hide_index=True,
            )
    else:
        st.info("Run `python src/task4_part1_compare.py` to populate Part 1.")

    st.divider()
    st.subheader("Part 2 — Legal Meeting Understanding & Client A Minutes")
    if t4_p2:
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Train / Dev / Eval Spans", f"{t4_p2['data_counts']['train_spans']} / {t4_p2['data_counts']['dev_spans']} / {t4_p2['data_counts']['public_eval_spans']}")
        k2.metric("Initial Baseline Macro-F1", f"{t4_p2['initial_macro_f1']:.4f}")
        k3.metric("Fine-Tuned Macro-F1", f"{t4_p2['finetuned_macro_f1']:.4f}")
        k4.metric("Best Dev C", str(t4_p2["best_c_on_dev"]))

        mins = t4_p2["client_a_minutes"]
        if active_matter != "matter-a":
            st.warning("🔒 Client A's meeting transcript and generated minutes are strictly hidden while **`matter-b`** is active.")
        else:
            st.markdown(f"**Minutes Source:** `{mins['meeting_source']}` | **Checkpoint:** `{t4_p2['model_checkpoint']}`")
            mc1, mc2 = st.columns(2)
            with mc1:
                st.markdown("##### Decisions")
                for d in mins.get("decisions", []):
                    st.write(f"- **[{d['status']}]** `{d['turn_id']}` ({d['speaker']}): {d['supporting_passage']}")
            with mc2:
                st.markdown("##### Pending Actions")
                for a in mins.get("pending_actions", []):
                    st.write(
                        f"- **Owner:** `{a['owner']}` | **Deadline:** `{a['deadline']}` — "
                        f"`{a['turn_id']}` ({a['speaker']}): {a['supporting_passage']}"
                    )
    else:
        st.info("Run `python src/task4_part2_meeting.py` to populate Part 2.")

# === TAB 5: Task 5 Dependability ===
with tab_t5:
    st.subheader("Task 5 — Benchmarks, Isolation, Corrected Copy & Failure Simulation")
    if t5_report:
        st.markdown("#### 1. Before / After Benchmark (10 Public Queries × 2 = 20 requests, ~1M words)")
        b = t5_report["benchmark_before"]
        a = t5_report["benchmark_after"]
        bench_df = pd.DataFrame([
            {
                "Mode": "Before (Uncached Hybrid)",
                "Total Time (ms)": b["total_time_ms"],
                "Avg ms/req": b["avg_ms_per_request"],
                "Peak RAM (MB)": b["peak_ram_mb"],
                "Cache Hits": b["cache_hits"],
                "Recall@5": b["recall_at_5"],
                "MRR@5": b["mrr_at_5"],
            },
            {
                "Mode": "After (Client & Version-Scoped Cache)",
                "Total Time (ms)": a["total_time_ms"],
                "Avg ms/req": a["avg_ms_per_request"],
                "Peak RAM (MB)": a["peak_ram_mb"],
                "Cache Hits": a["cache_hits"],
                "Recall@5": a["recall_at_5"],
                "MRR@5": a["mrr_at_5"],
            },
        ])
        st.dataframe(bench_df, use_container_width=True, hide_index=True)

        st.markdown("#### 2. Corrected Reply Selector (`response_v2.pdf` Current vs Old `v1` Citation)")
        ver_choice = st.radio(
            "Select active reply for Client A",
            options=["response_v2.pdf (Corrected — Current)", "response_v1.pdf (Original — Old Citation)"],
            horizontal=True,
        )
        vc = t5_report["version_check"]
        if "response_v2" in ver_choice:
            st.success(
                f"✅ Current reply **`response_v2.pdf`** states **`{vc['response_v2']['date']}`** "
                f"| Petition date remains **`{vc['petition']['date']}`**."
            )
            st.caption(f"Supporting sentence: {vc['response_v2']['exact_sentence']}")
        else:
            st.warning(
                f"⚠️ Viewing old citation **`response_v1.pdf`** (**`{vc['response_v1']['date']}`**). "
                "A newer corrected copy (`response_v2.pdf` — `30 March 2026`) is available."
            )
            st.caption(f"Original sentence: {vc['response_v1']['exact_sentence']}")

        st.markdown("#### 3. Client B Isolation Check")
        iso = t5_report["client_isolation"]
        st.success(
            f"✅ Active client **`{iso['active_client']}`** — Leaks detected: **`{iso['leaks_detected']}`** | "
            f"Blocked private items: `{', '.join(iso['blocked_items'])}`"
        )

        st.markdown("#### 4. Simulated Failure & Diagnostics")
        if st.button("Simulate Unreadable PDF Failure"):
            fail = t5.simulate_unreadable_file()
            st.error(fail["user_message"])
            st.json(fail)

        st.markdown("#### 5. Growth & GPU Analysis")
        ga = t5_report["growth_analysis"]
        st.info(
            f"**First bottleneck at scale:** {ga['first_bottleneck']}  \n\n"
            f"**Would a GPU help?** {ga['would_gpu_help']}"
        )
    else:
        st.info("Run `python src/task5_dependability.py` to generate Task 5 benchmarks.")

# === TAB 6: Extracted Docs (Task 1) ===
with tab_docs:
    st.subheader(f"Visible Extracted Documents for `{active_matter}`")
    visible_docs = [d for d in extracted_docs if d.get("owner") in {"shared", active_matter}]
    st.caption(f"Showing {len(visible_docs)} documents allowed for `{active_matter}`.")

    for doc in visible_docs:
        label = f"[{doc['owner']}] {doc['file']}  —  method: {doc.get('method', 'unknown')}"
        with st.expander(label):
            if doc.get("method", "").startswith("ocr_failed"):
                st.error(f"OCR pending for this scanned PDF (`{doc['method']}`).")
            else:
                if "response_v1.pdf" in doc["file"]:
                    st.warning("⚠️ **Superseded Copy:** `response_v2.pdf` is available.")
                st.text_area("Extracted Text", value=doc.get("text", ""), height=200, key=f"txt_{doc['file']}")

# === TAB 7: Old Link & Version Check (v1 -> v2) ===
with tab_versions:
    st.subheader("Immutable Version Check (`matter-a`)")
    if "selected_ver" not in st.session_state:
        st.session_state.selected_ver = "response_v1.pdf"

    col1, col2 = st.columns(2)
    with col1:
        if st.button("Open Old Link: `response_v1.pdf`"):
            st.session_state.selected_ver = "response_v1.pdf"
    with col2:
        if st.button("Open Latest Copy: `response_v2.pdf`"):
            st.session_state.selected_ver = "response_v2.pdf"

    chosen = st.session_state.selected_ver
    meta = VERSION_MAP[chosen]
    if meta["newer_doc"]:
        st.warning(f"⚠️ Viewing **original version** (`{chosen}`). Newer copy (`{meta['newer_doc']}`) is available.")
        if st.button(f"Jump to `{meta['newer_doc']}`"):
            st.session_state.selected_ver = meta["newer_doc"]
            st.rerun()
    else:
        st.success(f"✅ Viewing latest version: **`{chosen}`** (`{meta['version']}`).")

    matched = next((d for d in extracted_docs if chosen in d.get("file", "")), None)
    if matched:
        st.text_area(f"Contents of {chosen}", value=matched.get("text", ""), height=260, key=f"ver_{chosen}")

        with tab_judiciary:
          from src.judiciary_upgrades import (
    build_disputed_issues_matrix,
    check_precedent_alerts,
    build_case_chronology,
    check_statute_cross_references,
)

#  tab_judiciary 
with tab_judiciary:  # <- apna tab variable name use karo
    st.subheader("1. Disputed-Issues Matrix (Bench Memo View)")
    st.caption("Built directly on Task 4 deterministic comparison flags (status, amount, date).")

    df_matrix = build_disputed_issues_matrix()
    if df_matrix is not None:
        st.dataframe(df_matrix, use_container_width=True, hide_index=True)
    else:
        st.warning("data_artifacts/task4_part1_report.json not found. Run python src/task4_part1_compare.py first.")

    st.divider()

    st.subheader("2. Overruled Precedent Alert (GraphRAG Lookup)")
    st.caption("Checks incoming OVERRULES / DISTINGUISHES / SUPERSEDES edges in your local Knowledge Graph.")

    doc_id = st.text_input("Enter Judgment / Document ID to check", value="sc-796c056cd27c4167")
    if st.button("Check Precedent Status"):
        alerts = check_precedent_alerts(doc_id.strip())
        if alerts:
            for a in alerts:
                st.warning(f"Alert: `{doc_id}` was **{a['relation']}** by `{a['source']}`.")
                if a["snippet"]:
                    st.caption(f"Evidence: {a['snippet']}")
        else:
            st.success(f"No OVERRULES/DISTINGUISHES alerts found for `{doc_id}` in the current graph.")

            st.divider()

    st.subheader("3. Automated Case Chronology (Timeline Builder)")
    st.caption("Paste text from one or more filings to extract and sort dates locally.")
    sample_v1 = st.text_area("Response v1 / Filing A text", value="Payment was recorded on 28 March 2026 under invoice #104.")
    sample_v2 = st.text_area("Response v2 / Filing B text", value="Updated receipt issued on 30 March 2026 revising the payment date.")
    if st.button("Build Timeline"):
        df_timeline = build_case_chronology({"filing_v1": sample_v1, "filing_v2": sample_v2})
        if not df_timeline.empty:
            st.dataframe(df_timeline, use_container_width=True, hide_index=True)
        else:
            st.info("No dates detected in format '28 March 2026'.")

    st.divider()

    st.subheader("4. Statute Cross-Reference Checker (IPC/CrPC/IEA → BNS/BNSS/BSA)")
    legal_text = st.text_input(
        "Paste legal text or citation",
        value="FIR registered under Section 420 IPC and Section 65B Evidence Act.",
    )
    if st.button("Check Statute Mapping"):
        df_statutes = check_statute_cross_references(legal_text)
        if df_statutes is not None:
            st.dataframe(df_statutes, use_container_width=True, hide_index=True)
        else:
            st.info("No mapped IPC/CrPC/IEA sections found in the starter table.")