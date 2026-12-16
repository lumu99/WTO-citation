"""引用网络：报告 → 被引案件，边按功能着色。"""
from __future__ import annotations

import io

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
import streamlit as st

from data_access import load_anchor_gold
from ui.theme import page_header, ALL_LABELS, LABEL_COLORS, LABEL_CN


@st.cache_resource(show_spinner="正在构建引用网络…")
def _build_network(min_cites: int):
    df = load_anchor_gold()
    df = df[df["function_label"].notna() & (df["function_label"] != "")]
    counts = df["cited_case_id"].dropna().value_counts()
    keep = set(counts[counts >= min_cites].index)
    df = df[df["cited_case_id"].isin(keep)]
    edges = df.groupby(["doc_id", "cited_case_id", "function_label"]).size().reset_index(name="n")
    G = nx.Graph()
    for _, r in edges.iterrows():
        src, tgt = str(r["doc_id"]), str(r["cited_case_id"])
        G.add_node(src, kind="report"); G.add_node(tgt, kind="case")
        if G.has_edge(src, tgt):
            G[src][tgt]["labels"].add(r["function_label"])
        else:
            G.add_edge(src, tgt, labels={r["function_label"]})
    return G


def _render_graph(G) -> io.BytesIO:
    reports = sorted([n for n in G.nodes if G.nodes[n].get("kind") == "report"])
    cases = sorted([n for n in G.nodes if G.nodes[n].get("kind") == "case"])
    pos = {}
    for i, r in enumerate(reports):
        pos[r] = (0.0, (i + 1) / (len(reports) + 1))
    for i, c in enumerate(cases):
        pos[c] = (1.0, (i + 1) / (len(cases) + 1))

    h = max(6.0, 0.30 * max(len(reports), len(cases)))
    fig, ax = plt.subplots(figsize=(12, h))
    for label in ALL_LABELS:
        eds = [(u, v) for u, v, d in G.edges(data=True) if label in d.get("labels", set())]
        if eds:
            nx.draw_networkx_edges(G, pos, edgelist=eds, edge_color=LABEL_COLORS[label],
                                   alpha=0.5, width=1.2, ax=ax)
    nx.draw_networkx_nodes(G, pos, nodelist=reports, node_color="#94A3B8", node_size=80, ax=ax, alpha=0.9)
    nx.draw_networkx_nodes(G, pos, nodelist=cases, node_color="#A65E2E", node_size=150, ax=ax, alpha=0.95)
    nx.draw_networkx_labels(G, pos, labels={n: n for n in reports + cases}, font_size=7, ax=ax)

    from matplotlib.lines import Line2D
    handles = [Line2D([0], [0], color=LABEL_COLORS[k], lw=2.2, label=f"{k} {LABEL_CN.get(k, '')}") for k in ALL_LABELS]
    handles += [Line2D([0], [0], marker="o", color="w", markerfacecolor="#A65E2E", markersize=9, label="被引案件"),
                Line2D([0], [0], marker="o", color="w", markerfacecolor="#94A3B8", markersize=6, label="引用报告")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.06), ncol=7, fontsize=8, frameon=False)
    ax.set_xlim(-0.16, 1.16); ax.set_ylim(-0.02, 1.02); ax.axis("off")

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(fig); buf.seek(0)
    return buf


def render() -> None:
    page_header("报告 → 被引案件的引用关系；边按引用功能着色。宽度滑块可控制密度。")
    min_cites = st.slider("只保留被引 ≥ N 次的案件", 1, 14, 8, help="N 越大，节点越少、越干净")
    G = _build_network(min_cites)
    if G.number_of_edges() == 0:
        st.info("当前阈值下没有可绘制的引用关系，把 N 调小一点。")
        return
    buf = _render_graph(G)
    st.image(buf, use_container_width=True)
    n_case = sum(1 for n in G.nodes if G.nodes[n].get("kind") == "case")
    st.caption(
        f"{G.number_of_nodes()} 个节点（{n_case} 个被引案件、{G.number_of_nodes() - n_case} 份报告）、"
        f"{G.number_of_edges()} 条边 · 阈值 ≥ {min_cites} 次"
    )
