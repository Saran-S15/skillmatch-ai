"""Plotly visualization helpers for SkillMatch AI (dark luxury theme)."""

from __future__ import annotations

from typing import Dict, List, Set

import networkx as nx
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from models.matcher import RoleMatchResult

# Shared frosted glass layout defaults for cohesive Apple-inspired UI
_FONT_FAMILY = "Outfit, 'DM Sans', -apple-system, BlinkMacSystemFont, sans-serif"
_PLOT_BG = "rgba(255, 255, 255, 0.025)"
_PAPER_BG = "rgba(0, 0, 0, 0)"
_GRID_COLOR = "rgba(255, 255, 255, 0.08)"
_TEXT_COLOR = "#E2E8F0"


def _apply_premium_layout(fig: go.Figure, title: str, height: int) -> go.Figure:
    """Apply consistent dark glass styling and typography to a Plotly figure."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color="#F8FAFC", family=_FONT_FAMILY)),
        font=dict(family=_FONT_FAMILY, color=_TEXT_COLOR, size=12),
        paper_bgcolor=_PAPER_BG,
        plot_bgcolor=_PLOT_BG,
        height=height,
        template="plotly_dark",
        hoverlabel=dict(
            bgcolor="#1E293B",
            bordercolor="#6366F1",
            font=dict(family=_FONT_FAMILY, color="#F8FAFC", size=12),
        ),
    )
    fig.update_xaxes(gridcolor=_GRID_COLOR, zerolinecolor=_GRID_COLOR)
    fig.update_yaxes(gridcolor=_GRID_COLOR, zerolinecolor=_GRID_COLOR)
    return fig


def plot_role_comparison(
    role_matches: List[RoleMatchResult], selected_role: str
) -> go.Figure:
    """
    Create a Plotly bar chart of match scores across all 12 roles,
    highlighting the best-fit role (and indicating the selected role).
    """
    df = pd.DataFrame(
        [
            {
                "Role": r.role,
                "Match Score": r.match_score,
                "Matched Skills": len(r.matched_skills),
                "Missing Skills": len(r.missing_skills),
            }
            for r in role_matches
        ]
    ).sort_values("Match Score", ascending=True)

    best_score = df["Match Score"].max()
    best_roles = set(df[df["Match Score"] == best_score]["Role"])

    colors = []
    tags = []
    for role in df["Role"]:
        if role in best_roles:
            colors.append("#10B981")  # Emerald for best-fit
            tags.append("Best Fit")
        elif role == selected_role:
            colors.append("#6366F1")  # Electric indigo for selected role
            tags.append("Selected")
        else:
            colors.append("#475569")  # Muted slate for other roles
            tags.append("Other")

    fig = go.Figure(
        go.Bar(
            x=df["Match Score"],
            y=df["Role"],
            orientation="h",
            marker=dict(color=colors, line=dict(width=0), cornerradius=6),
            text=[
                f"{s:.1f}% ({t})" if t != "Other" else f"{s:.1f}%"
                for s, t in zip(df["Match Score"], tags)
            ],
            textposition="outside",
            textfont=dict(color="#E2E8F0", size=11),
            customdata=list(zip(df["Matched Skills"], df["Missing Skills"], tags)),
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Match Score: %{x:.1f}%<br>"
                "Matched: %{customdata[0]} | Missing: %{customdata[1]}<br>"
                "Status: %{customdata[2]}<extra></extra>"
            ),
        )
    )
    _apply_premium_layout(
        fig, "Internship Role Match Comparison (Best Fit Highlighted)", height=470
    )
    fig.update_layout(
        xaxis=dict(title="Weighted Skill Match Score (%)", range=[0, 116]),
        yaxis=dict(title=""),
        margin=dict(l=10, r=35, t=52, b=32),
    )
    return fig


def plot_semantic_vs_tfidf(role_matches: List[RoleMatchResult]) -> go.Figure:
    """
    Create a side-by-side grouped bar chart comparing TF-IDF cosine similarity
    vs. Sentence-Transformer (`all-MiniLM-L6-v2`) cosine similarity per role.
    """
    df = pd.DataFrame(
        [
            {
                "Role": r.role,
                "TF-IDF + Cosine (%)": r.tfidf_score,
                "all-MiniLM-L6-v2 + Cosine (%)": r.semantic_score,
            }
            for r in role_matches
        ]
    ).sort_values("all-MiniLM-L6-v2 + Cosine (%)", ascending=False)

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="TF-IDF + Cosine",
            x=df["Role"],
            y=df["TF-IDF + Cosine (%)"],
            marker=dict(color="#64748B", cornerradius=5),
        )
    )
    fig.add_trace(
        go.Bar(
            name="all-MiniLM-L6-v2 + Cosine",
            x=df["Role"],
            y=df["all-MiniLM-L6-v2 + Cosine (%)"],
            marker=dict(color="#818CF8", cornerradius=5),
        )
    )
    _apply_premium_layout(
        fig, "Semantic Embeddings vs. TF-IDF Cosine Similarity by Role", height=470
    )
    fig.update_layout(
        barmode="group",
        xaxis_tickangle=-32,
        yaxis=dict(title="Cosine Similarity Score (%)", range=[0, 100]),
        margin=dict(l=10, r=20, t=56, b=85),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            bgcolor="rgba(0,0,0,0)",
        ),
    )
    return fig


def plot_what_if_gains(priority_df: pd.DataFrame) -> go.Figure:
    """
    Plot horizontal bars ranking every missing skill by its individual
    match-score gain (%) for the What-If simulator.
    """
    df = priority_df.sort_values("Individual Score Gain (%)", ascending=True)
    color_map = {
        "Critical": "#F43F5E",
        "Important": "#F59E0B",
        "Nice-to-have": "#38BDF8",
    }
    colors = [color_map.get(p, "#64748B") for p in df["Priority"]]

    fig = go.Figure(
        go.Bar(
            x=df["Individual Score Gain (%)"],
            y=df["Skill"],
            orientation="h",
            marker=dict(color=colors, cornerradius=6),
            text=[f"+{v:.1f}%" for v in df["Individual Score Gain (%)"]],
            textposition="outside",
            textfont=dict(color="#E2E8F0", size=11),
            customdata=list(zip(df["Priority"], df["Est. Hours"])),
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Single-Skill Gain: +%{x:.1f}%<br>"
                "Priority: %{customdata[0]} | Est. Hours: %{customdata[1]}h<extra></extra>"
            ),
        )
    )
    _apply_premium_layout(
        fig,
        "Individual Skill Impact Ranking (Highest-Impact First)",
        height=max(310, 44 * len(df) + 100),
    )
    fig.update_layout(
        xaxis=dict(
            title="Match Score Gain if Learned (%)",
            range=[0, max(df["Individual Score Gain (%)"].max() * 1.25, 10)],
        ),
        yaxis=dict(title=""),
        margin=dict(l=10, r=35, t=52, b=32),
    )
    return fig


def plot_skill_knowledge_graph(
    graph: nx.DiGraph,
    learned_skills: Set[str],
    missing_skills: Set[str],
    prereq_skills: Set[str],
) -> go.Figure:
    """
    Render the prerequisite-aware skill DAG in Plotly.

    - Emerald: Learned skills
    - Rose: Missing target role skills
    - Amber: Missing prerequisite skills needed along the path
    - Slate: Other skills in the knowledge graph
    """
    pos: Dict[str, tuple[float, float]] = {}
    generations = list(nx.topological_generations(graph))
    for layer_idx, layer_nodes in enumerate(generations):
        sorted_nodes = sorted(layer_nodes)
        n = len(sorted_nodes)
        for row_idx, node in enumerate(sorted_nodes):
            y_val = (n - 1) / 2.0 - row_idx
            pos[node] = (float(layer_idx) * 2.2, y_val * 1.35)

    edge_x: List[float | None] = []
    edge_y: List[float | None] = []
    annotations = []

    for u, v in graph.edges():
        if u not in pos or v not in pos:
            continue
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])

        is_active = (v in missing_skills or v in prereq_skills) and (
            u in missing_skills or u in prereq_skills or u in learned_skills
        )
        annotations.append(
            dict(
                ax=x0,
                ay=y0,
                x=x1,
                y=y1,
                xref="x",
                yref="y",
                axref="x",
                ayref="y",
                showarrow=True,
                arrowhead=2,
                arrowsize=1.0,
                arrowwidth=1.6 if is_active else 0.8,
                arrowcolor="#FB7185" if is_active else "rgba(148, 163, 184, 0.3)",
                opacity=0.9 if is_active else 0.45,
            )
        )

    edge_trace = go.Scatter(
        x=edge_x,
        y=edge_y,
        line=dict(width=1, color="rgba(148, 163, 184, 0.25)"),
        hoverinfo="none",
        mode="lines",
        showlegend=False,
    )

    groups = {
        "Learned Skill": ("#10B981", []),
        "Missing (Target Role)": ("#F43F5E", []),
        "Missing (Prerequisite)": ("#F59E0B", []),
        "Other Knowledge Graph Skill": ("#64748B", []),
    }

    for node in graph.nodes():
        if node in learned_skills:
            groups["Learned Skill"][1].append(node)
        elif node in missing_skills:
            groups["Missing (Target Role)"][1].append(node)
        elif node in prereq_skills:
            groups["Missing (Prerequisite)"][1].append(node)
        else:
            groups["Other Knowledge Graph Skill"][1].append(node)

    node_traces = []
    for label, (color, nodes) in groups.items():
        if not nodes:
            continue
        node_x = [pos[n][0] for n in nodes]
        node_y = [pos[n][1] for n in nodes]
        hover_texts = []
        for n in nodes:
            prereqs = list(graph.predecessors(n))
            dependents = list(graph.successors(n))
            hover_texts.append(
                f"<b>{n}</b><br>"
                f"Status: {label}<br>"
                f"Prerequisites: {', '.join(prereqs) if prereqs else 'None'}<br>"
                f"Unlocks: {', '.join(dependents) if dependents else 'Capstone / Role-ready'}"
            )
        node_traces.append(
            go.Scatter(
                x=node_x,
                y=node_y,
                mode="markers+text",
                name=label,
                text=nodes,
                textposition="top center",
                textfont=dict(size=9.5, color="#E2E8F0"),
                hovertext=hover_texts,
                hoverinfo="text",
                marker=dict(
                    size=17 if label != "Other Knowledge Graph Skill" else 11,
                    color=color,
                    line=dict(width=1.5, color="#0B1120"),
                ),
            )
        )

    fig = go.Figure(data=[edge_trace] + node_traces)
    _apply_premium_layout(
        fig,
        "Skill Prerequisite Knowledge Graph (Left = Foundations → Right = Advanced)",
        height=640,
    )
    fig.update_layout(
        showlegend=True,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            bgcolor="rgba(0,0,0,0)",
        ),
        hovermode="closest",
        annotations=annotations,
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        margin=dict(l=10, r=10, t=72, b=20),
    )
    return fig


def plot_progress_history(history_df: pd.DataFrame) -> go.Figure:
    """
    Plot a Plotly line chart tracking match score & credibility score over time.
    """
    df = history_df.copy()
    fig = px.line(
        df,
        x="analyzed_at",
        y="match_score",
        color="role",
        markers=True,
        hover_data={
            "resume_name": True,
            "credibility_score": True,
            "semantic_score": True,
            "tfidf_score": True,
        },
        labels={
            "analyzed_at": "Analysis Timestamp",
            "match_score": "Match Score (%)",
            "role": "Target Role",
        },
        color_discrete_sequence=[
            "#818CF8",
            "#10B981",
            "#F59E0B",
            "#38BDF8",
            "#F43F5E",
            "#A78BFA",
        ],
    )
    fig.update_traces(line=dict(width=3), marker=dict(size=9))
    _apply_premium_layout(fig, "Resume Match Score Progress Over Time", height=430)
    fig.update_yaxes(range=[0, 105])
    fig.update_layout(margin=dict(l=10, r=20, t=52, b=40))
    return fig
