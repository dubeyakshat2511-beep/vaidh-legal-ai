from pathlib import Path
import networkx as nx
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pyvis.network import Network

ARTIFACTS = Path("data_artifacts")

def load_graph():
    for name in ("legal_graph.gml", "task2_curated_graph.gml"):
        p = ARTIFACTS / name
        if p.exists():
            return nx.read_gml(str(p))
    return None

def render_interactive_graph(G, height_px=420):
    """Generates a dark-mode interactive PyVis HTML graph matching your nodes & edges."""
    net = Network(
        height=f"{height_px}px",
        width="100%",
        bgcolor="#0e1117",
        font_color="#e6edf3",
        directed=G.is_directed(),
    )
    net.force_atlas_2based(gravity=-45, central_gravity=0.01, spring_length=95)

    palette = ["#38bdf8", "#f59e0b", "#a78bfa", "#34d399", "#fb7185"]

    for i, (node, data) in enumerate(G.nodes(data=True)):
        deg = G.degree(node)
        ntype = str(data.get("type", data.get("node_type", "")))
        if "case" in ntype.lower() or "sc-" in str(node).lower():
            color = palette[1]   # Amber/Gold
        elif "section" in ntype.lower() or "act" in ntype.lower():
            color = palette[0]   # Cyan/Blue
        else:
            color = palette[i % len(palette)]

        net.add_node(
            str(node),
            label=str(node)[:22],
            title=f"Node: {node}\nDegree: {deg}\nType: {ntype or 'entity'}",
            size=10 + min(deg * 3, 22),
            color=color,
        )

    for src, dst, data in G.edges(data=True):
        label = str(data.get("relation", data.get("label", "")))
        net.add_edge(
            str(src),
            str(dst),
            title=label,
            color="rgba(148, 163, 184, 0.35)",
            width=1.2,
        )

    return net.generate_html()

def make_relevancy_chart(scores=None):
    """Dark-mode line chart with gradient fill."""
    if not scores:
        scores = [0.92, 0.88, 0.74, 0.69, 0.61, 0.58, 0.49, 0.44, 0.38, 0.31]
    df = pd.DataFrame({"Rank": list(range(1, len(scores) + 1)), "Relevancy": scores})
    fig = px.area(df, x="Rank", y="Relevancy", title="Relevancy Score (Top Retrieved)")
    fig.update_traces(line_color="#38bdf8", fillcolor="rgba(56, 189, 248, 0.18)")
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0e1117",
        plot_bgcolor="#0e1117",
        height=240,
        margin=dict(l=20, r=20, t=40, b=20),
    )
    return fig

def make_similarity_heatmap(G):
    """Dark-mode orange/red adjacency/similarity heatmap of the top connected nodes."""
    top_nodes = [n for n, _ in sorted(G.degree(), key=lambda x: x[1], reverse=True)[:8]]
    short = [str(n)[:12] for n in top_nodes]
    mat = np.zeros((len(top_nodes), len(top_nodes)))
    for i, u in enumerate(top_nodes):
        for j, v in enumerate(top_nodes):
            if i == j:
                mat[i, j] = 1.0
            elif G.has_edge(u, v) or G.has_edge(v, u):
                mat[i, j] = 0.8
            else:
                mat[i, j] = 0.15

    fig = go.Figure(
        data=go.Heatmap(
            z=mat,
            x=short,
            y=short,
            colorscale="YlOrRd",
            showscale=True,
        )
    )
    fig.update_layout(
        title="Similarity / Connection Heatmap",
        template="plotly_dark",
        paper_bgcolor="#0e1117",
        plot_bgcolor="#0e1117",
        height=240,
        margin=dict(l=20, r=20, t=40, b=20),
    )
    return fig