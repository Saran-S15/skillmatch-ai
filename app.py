"""
SkillMatch AI: Resume-to-Internship Matcher with Skill Gap Detection and Learning Roadmap.

Frosted-Glass Bento Dashboard integrating:
- Resume parsing (PDF via pdfplumber & TXT) + section detection
- Dictionary + Sentence-Transformer (all-MiniLM-L6-v2) + TF-IDF role matching
- Claimed vs. Proven Resume Credibility Scoring
- Evidence highlighting, priority ranking, mini-project recommendations
- What-If Skill Simulator & single-skill impact ranking
- Prerequisite-aware NetworkX topological Roadmap & Readiness Date Predictor
- SQLite Progress Tracker
- Mock Interview Prep, GitHub Skill Verifier & Resume Bullet Improver
"""

from __future__ import annotations

import copy
import hashlib
import html
import os
import re
from datetime import date, timedelta
from typing import Dict, List, Set

import pandas as pd
import streamlit as st

from db.database import clear_history, init_db, load_history, save_analysis
from models.matcher import (
    RoleMatchResult,
    SkillEvidence,
    _load_embedding_model,
    compute_credibility_score,
    compute_role_matches,
    encode_role_profiles,
    encode_skill_catalog,
    extract_all_skills,
    generate_semantic_comparison_note,
    rank_missing_skills,
    simulate_what_if,
)
from utils.bullet_improver import analyze_bullets
from utils.charts import (
    plot_progress_history,
    plot_role_comparison,
    plot_semantic_vs_tfidf,
    plot_skill_knowledge_graph,
    plot_what_if_gains,
)
from utils.data_loader import SkillMatchDatasets, load_datasets
from utils.github_verifier import verify_github_skills
from utils.resume_parser import extract_text_from_bytes, parse_resume_text
from utils.roadmap import (
    build_skill_graph,
    collect_required_learning_nodes,
    generate_weekly_roadmap,
    predict_readiness_date,
)

# ---------------------------------------------------------------------------
# Page Configuration & Apple-Inspired Frosted Glass CSS
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="SkillMatch AI | Internship Matcher & Roadmap",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:ital,opsz,wght@0,9..40,400;0,9..40,500;0,9..40,600;0,9..40,700&family=JetBrains+Mono:wght@500;600&family=Outfit:wght@500;600;700;800&display=swap');

    :root {
        --font-sans: -apple-system, BlinkMacSystemFont, "SF Pro Text", "SF Pro Display", "DM Sans", "Outfit", system-ui, sans-serif;
        --font-display: -apple-system, BlinkMacSystemFont, "SF Pro Display", "Outfit", "DM Sans", system-ui, sans-serif;
        --glass-bg: rgba(255, 255, 255, 0.055);
        --glass-bg-hover: rgba(255, 255, 255, 0.085);
        --glass-border: rgba(255, 255, 255, 0.14);
        --glass-highlight: rgba(255, 255, 255, 0.22);
        --text-main: #F8FAFC;
        --text-soft: #94A3B8;
    }

    html, body, [class*="css"], .stApp, button, input, select, textarea {
        font-family: var(--font-sans) !important;
        color: var(--text-main);
        -webkit-font-smoothing: antialiased;
        -moz-osx-font-smoothing: grayscale;
    }

    /* Ambient Mesh Gradient Backdrop so Frosted Glass Surfaces Refract Soft Color */
    .stApp {
        background:
            radial-gradient(ellipse 65% 50% at 10% 5%, rgba(99, 102, 241, 0.22), transparent 60%),
            radial-gradient(ellipse 55% 45% at 90% 10%, rgba(16, 185, 129, 0.16), transparent 58%),
            radial-gradient(ellipse 50% 45% at 50% 95%, rgba(56, 189, 248, 0.12), transparent 62%),
            linear-gradient(180deg, #0B101E 0%, #0F172A 55%, #0A0F1D 100%);
        background-attachment: fixed;
    }

    h1, h2, h3, h4, .hero-title, .section-hdr, [data-testid="stMetricValue"] {
        font-family: var(--font-display) !important;
        letter-spacing: -0.025em;
    }

    .block-container {
        padding-top: 1.25rem;
        padding-bottom: 3rem;
        max-width: 1420px;
    }

    /* Frosted Glass Sidebar */
    section[data-testid="stSidebar"] {
        background: rgba(15, 23, 42, 0.62) !important;
        backdrop-filter: blur(26px) saturate(165%);
        -webkit-backdrop-filter: blur(26px) saturate(165%);
        border-right: 1px solid var(--glass-border);
    }

    /* Frosted Glass Bento Containers (`st.container(border=True)`) */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background: var(--glass-bg) !important;
        backdrop-filter: blur(22px) saturate(160%);
        -webkit-backdrop-filter: blur(22px) saturate(160%);
        border: 1px solid var(--glass-border) !important;
        border-top: 1px solid var(--glass-highlight) !important;
        border-radius: 20px !important;
        padding: 18px 20px !important;
        box-shadow:
            0 16px 36px -14px rgba(0, 0, 0, 0.55),
            inset 0 1px 0 rgba(255, 255, 255, 0.14);
    }

    /* 3D Glossy Emoji Medallions */
    .medallion-3d {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 36px;
        height: 36px;
        border-radius: 11px;
        font-size: 1.15rem;
        background: linear-gradient(145deg, rgba(129, 140, 248, 0.34), rgba(255, 255, 255, 0.06));
        border: 1px solid rgba(255, 255, 255, 0.24);
        box-shadow:
            0 8px 18px -4px rgba(0, 0, 0, 0.5),
            inset 0 1px 1px rgba(255, 255, 255, 0.36),
            inset 0 -2px 4px rgba(0, 0, 0, 0.25);
        text-shadow: 0 3px 6px rgba(0, 0, 0, 0.4);
        vertical-align: middle;
        margin-right: 10px;
        flex-shrink: 0;
    }
    .medallion-3d.emerald {
        background: linear-gradient(145deg, rgba(16, 185, 129, 0.35), rgba(255, 255, 255, 0.06));
        border-color: rgba(110, 231, 183, 0.36);
    }
    .medallion-3d.amber {
        background: linear-gradient(145deg, rgba(245, 158, 11, 0.35), rgba(255, 255, 255, 0.06));
        border-color: rgba(252, 211, 77, 0.36);
    }
    .medallion-3d.rose {
        background: linear-gradient(145deg, rgba(244, 63, 94, 0.35), rgba(255, 255, 255, 0.06));
        border-color: rgba(253, 164, 175, 0.36);
    }
    .emoji-3d-inline {
        display: inline-block;
        filter: drop-shadow(0 3px 4px rgba(0, 0, 0, 0.5));
        transform: translateY(-1px);
        margin-right: 4px;
    }

    /* Compact Apple-Style Frosted Top Bar */
    .hero-banner {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 18px;
        padding: 16px 24px;
        margin-bottom: 1.1rem;
        border-radius: 20px;
        background: linear-gradient(135deg, rgba(255, 255, 255, 0.085) 0%, rgba(255, 255, 255, 0.035) 100%);
        backdrop-filter: blur(24px) saturate(170%);
        -webkit-backdrop-filter: blur(24px) saturate(170%);
        border: 1px solid rgba(255, 255, 255, 0.16);
        border-top: 1px solid rgba(255, 255, 255, 0.28);
        box-shadow:
            0 20px 44px -18px rgba(0, 0, 0, 0.6),
            inset 0 1px 0 rgba(255, 255, 255, 0.2);
    }
    .hero-left {
        display: flex;
        align-items: center;
        gap: 16px;
    }
    .hero-title {
        font-size: 1.65rem;
        font-weight: 700;
        margin: 0;
        background: linear-gradient(95deg, #FFFFFF 0%, #E0E7FF 52%, #A7F3D0 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        line-height: 1.15;
    }
    .hero-subtitle {
        color: #CBD5E1;
        font-size: 0.87rem;
        margin-top: 3px;
        font-weight: 400;
    }
    .hero-pills {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        justify-content: flex-end;
    }
    .hero-pill {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.76rem;
        padding: 6px 13px;
        border-radius: 999px;
        background: rgba(255, 255, 255, 0.07);
        border: 1px solid rgba(255, 255, 255, 0.16);
        color: #F1F5F9;
        white-space: nowrap;
        backdrop-filter: blur(12px);
    }
    .hero-pill.accent {
        border-color: rgba(110, 231, 183, 0.42);
        color: #6EE7B7;
        background: rgba(16, 185, 129, 0.14);
    }

    /* Section Header Bar */
    .section-hdr {
        display: flex;
        align-items: center;
        margin: 0.15rem 0 0.75rem 0;
        font-size: 1.12rem;
        font-weight: 700;
        color: #F8FAFC;
    }

    /* Frosted Glass KPI Tiles */
    div[data-testid="stMetric"] {
        background: linear-gradient(155deg, rgba(255, 255, 255, 0.08) 0%, rgba(255, 255, 255, 0.03) 100%);
        backdrop-filter: blur(20px) saturate(160%);
        -webkit-backdrop-filter: blur(20px) saturate(160%);
        border: 1px solid var(--glass-border);
        border-top: 1px solid var(--glass-highlight);
        border-radius: 18px;
        padding: 15px 18px;
        box-shadow: 0 12px 28px -12px rgba(0, 0, 0, 0.5);
        transition: transform 0.18s ease, background 0.18s ease, border-color 0.18s ease;
    }
    div[data-testid="stMetric"]:hover {
        transform: translateY(-2px);
        background: var(--glass-bg-hover);
        border-color: rgba(165, 180, 252, 0.42);
    }
    div[data-testid="stMetricLabel"] {
        color: #94A3B8 !important;
        font-size: 0.78rem !important;
        font-weight: 600 !important;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    div[data-testid="stMetricValue"] {
        color: #FFFFFF !important;
        font-size: 1.6rem !important;
        font-weight: 700 !important;
        font-variant-numeric: tabular-nums;
    }

    /* Apple-Style Segmented Pill Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 6px;
        background: rgba(255, 255, 255, 0.05);
        backdrop-filter: blur(18px);
        padding: 5px;
        border-radius: 14px;
        border: 1px solid var(--glass-border);
    }
    .stTabs [data-baseweb="tab"] {
        height: 40px;
        border-radius: 10px;
        padding: 0 16px;
        font-family: var(--font-display) !important;
        font-weight: 600;
        font-size: 0.9rem;
        color: #CBD5E1;
        background: transparent;
        border: none;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, rgba(99, 102, 241, 0.85), rgba(79, 70, 229, 0.9)) !important;
        color: #FFFFFF !important;
        box-shadow: 0 6px 16px -4px rgba(99, 102, 241, 0.55), inset 0 1px 0 rgba(255, 255, 255, 0.3);
    }
    .stTabs [data-baseweb="tab-highlight"] {
        display: none;
    }

    /* Frosted Glass Buttons */
    .stButton > button {
        border-radius: 12px;
        font-weight: 600;
        border: 1px solid rgba(255, 255, 255, 0.18);
        background: rgba(255, 255, 255, 0.07);
        backdrop-filter: blur(12px);
        color: #F8FAFC;
        transition: all 0.16s ease;
    }
    .stButton > button:hover {
        border-color: rgba(165, 180, 252, 0.55);
        background: rgba(99, 102, 241, 0.28);
        transform: translateY(-1px);
    }

    /* Frosted Evidence Quote Cards */
    .evidence-card {
        background: rgba(255, 255, 255, 0.045);
        backdrop-filter: blur(14px);
        color: #E2E8F0;
        border: 1px solid rgba(255, 255, 255, 0.11);
        border-left: 3.5px solid #818CF8;
        padding: 10px 14px;
        border-radius: 12px;
        margin-bottom: 8px;
        font-size: 0.89rem;
        line-height: 1.5;
    }
    .evidence-card small {
        color: #94A3B8;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.74rem;
    }
    .evidence-card mark {
        background: linear-gradient(135deg, #FDE047, #FBBF24);
        color: #0F172A;
        padding: 1px 6px;
        border-radius: 4px;
        font-weight: 700;
    }

    /* Skill Status Pills */
    .badge {
        display: inline-block;
        padding: 2px 10px;
        border-radius: 999px;
        font-size: 0.73rem;
        font-weight: 600;
        margin-right: 6px;
        border: 1px solid transparent;
    }
    .badge-proven { background: rgba(16, 185, 129, 0.16); color: #6EE7B7; border-color: rgba(16, 185, 129, 0.35); }
    .badge-weak { background: rgba(245, 158, 11, 0.16); color: #FCD34D; border-color: rgba(245, 158, 11, 0.35); }
    .badge-missing { background: rgba(244, 63, 94, 0.16); color: #FDA4AF; border-color: rgba(244, 63, 94, 0.35); }
    .badge-github { background: rgba(56, 189, 248, 0.16); color: #7DD3FC; border-color: rgba(56, 189, 248, 0.35); }
    .badge-semantic { background: rgba(167, 139, 250, 0.18); color: #DDD6FE; border-color: rgba(167, 139, 250, 0.38); }

    /* Sidebar Glass Mini-Stats */
    .sidebar-stat-box {
        background: rgba(255, 255, 255, 0.06);
        backdrop-filter: blur(14px);
        border: 1px solid rgba(255, 255, 255, 0.14);
        border-radius: 14px;
        padding: 11px 13px;
        font-size: 0.81rem;
        color: #CBD5E1;
        margin-top: 8px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# 3D SVG & Glossy Medallion Helpers
# ---------------------------------------------------------------------------
def _hero_svg_emblem() -> str:
    """Return a crisp 3D-shaded inline SVG emblem for the hero bar."""
    return (
        '<svg width="52" height="52" viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg">'
        "<defs>"
        '<radialGradient id="orbGrad" cx="35%" cy="30%" r="70%">'
        '<stop offset="0%" stop-color="#C7D2FE"/>'
        '<stop offset="48%" stop-color="#6366F1"/>'
        '<stop offset="100%" stop-color="#312E81"/>'
        "</radialGradient>"
        '<radialGradient id="coreGrad" cx="35%" cy="30%" r="65%">'
        '<stop offset="0%" stop-color="#A7F3D0"/>'
        '<stop offset="60%" stop-color="#10B981"/>'
        '<stop offset="100%" stop-color="#065F46"/>'
        "</radialGradient>"
        '<filter id="drop3d" x="-20%" y="-20%" width="140%" height="140%">'
        '<feDropShadow dx="0" dy="6" stdDeviation="4" flood-color="#000000" flood-opacity="0.5"/>'
        "</filter>"
        "</defs>"
        '<g filter="url(#drop3d)">'
        '<circle cx="32" cy="32" r="28" fill="url(#orbGrad)" stroke="rgba(255,255,255,0.4)" stroke-width="1.5"/>'
        '<circle cx="32" cy="32" r="18.5" fill="rgba(11,17,32,0.52)" stroke="rgba(224,231,255,0.42)" stroke-width="1.4"/>'
        '<circle cx="32" cy="32" r="10" fill="url(#coreGrad)" stroke="rgba(255,255,255,0.55)" stroke-width="1.2"/>'
        '<ellipse cx="24" cy="18" rx="9" ry="4.5" transform="rotate(-25 24 18)" fill="rgba(255,255,255,0.32)"/>'
        "</g>"
        "</svg>"
    )


def _section_header(emoji: str, title: str, tone: str = "indigo") -> None:
    """Render a section heading with a 3D glossy emoji medallion."""
    tone_cls = "" if tone == "indigo" else f" {tone}"
    st.markdown(
        f'<div class="section-hdr">'
        f'<span class="medallion-3d{tone_cls}">{emoji}</span>'
        f"<span>{html.escape(title)}</span>"
        f"</div>",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Cached Resource & Data Loaders
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_datasets() -> SkillMatchDatasets:
    """Load CSV knowledge tables once and cache across reruns."""
    return load_datasets()


@st.cache_resource(show_spinner="Loading semantic model (all-MiniLM-L6-v2)...")
def get_embedder():
    """Load and cache the `all-MiniLM-L6-v2` SentenceTransformer model."""
    return _load_embedding_model("all-MiniLM-L6-v2")


@st.cache_resource(show_spinner=False)
def get_skill_catalog():
    """Pre-encode all 51 skill descriptions once at startup."""
    return encode_skill_catalog(get_datasets(), get_embedder())


@st.cache_resource(show_spinner=False)
def get_role_profiles():
    """Pre-encode all 12 role profile texts once at startup."""
    return encode_role_profiles(get_datasets(), get_embedder())


@st.cache_resource(show_spinner=False)
def get_skill_graph():
    """Build the NetworkX prerequisite DAG once at startup."""
    return build_skill_graph(get_datasets())


@st.cache_data(show_spinner=False)
def extract_text_cached(file_bytes: bytes, filename: str) -> str:
    """Cache pdfplumber / text extraction keyed by file bytes and filename."""
    return extract_text_from_bytes(file_bytes, filename)


def _highlight_phrase_in_line(line_text: str, phrase: str, match_type: str) -> str:
    """Safely escape HTML and wrap matched phrases inside `<mark>` tags."""
    escaped_line = html.escape(line_text)
    if match_type == "Semantic":
        return f"<mark>{escaped_line}</mark>"
    escaped_phrase = re.escape(html.escape(phrase))
    return re.sub(
        f"({escaped_phrase})",
        r"<mark>\1</mark>",
        escaped_line,
        flags=re.IGNORECASE,
    )


def _get_sample_resumes() -> Dict[str, str]:
    """Return mapping of sample resume display name -> file path."""
    sample_dir = os.path.join(os.path.dirname(__file__), "sample_resumes")
    if not os.path.isdir(sample_dir):
        return {}
    files = sorted(
        f for f in os.listdir(sample_dir) if f.lower().endswith((".pdf", ".txt"))
    )
    return {f: os.path.join(sample_dir, f) for f in files}


# ---------------------------------------------------------------------------
# Isolated Bento Fragments (Instant Sub-View & Control Switching)
# ---------------------------------------------------------------------------
@st.fragment
def _render_intelligence_bento(
    role_matches: List[RoleMatchResult],
    selected_role: str,
    evidence_map: Dict[str, SkillEvidence],
) -> None:
    """Left Bento panel: Role Match Ranking & Semantic vs TF-IDF switcher."""
    with st.container(border=True):
        _section_header("📊", "Role & Semantic Intelligence", tone="indigo")
        chart_view = st.segmented_control(
            "Select chart view",
            options=["Role Match Ranking", "Semantic vs. TF-IDF"],
            default="Role Match Ranking",
            label_visibility="collapsed",
        )
        if chart_view == "Semantic vs. TF-IDF":
            st.plotly_chart(plot_semantic_vs_tfidf(role_matches), width="stretch")
        else:
            st.plotly_chart(
                plot_role_comparison(role_matches, selected_role), width="stretch"
            )
        st.info(generate_semantic_comparison_note(role_matches, evidence_map))


@st.fragment
def _render_skill_matrix_bento(
    selected_role: str,
    priority_df: pd.DataFrame,
    evidence_map: Dict[str, SkillEvidence],
    datasets: SkillMatchDatasets,
) -> None:
    """Right Bento panel: Missing Skills + Projects vs Claimed-vs-Proven Matrix."""
    with st.container(border=True):
        _section_header("🛡️", "Skill Gap & Credibility Matrix", tone="emerald")
        matrix_view = st.segmented_control(
            "Select table view",
            options=["Missing Skills & Projects", "Claimed vs. Proven"],
            default="Missing Skills & Projects",
            label_visibility="collapsed",
        )
        if matrix_view == "Claimed vs. Proven":
            st.caption(
                "**Proven**: used in Projects/Experience · **Weak**: Skills/Certs only · **Missing**: absent."
            )
            role_rows = datasets.roles[datasets.roles["role"] == selected_role]
            skill_table_rows = []
            for _, r_row in role_rows.iterrows():
                sk = str(r_row["skill"]).strip()
                w = int(r_row["weight"])
                ev = evidence_map[sk]
                gh_badge = "✅ GitHub-verified" if ev.github_verified else "—"
                skill_table_rows.append(
                    {
                        "Required Skill": sk,
                        "Weight": w,
                        "Credibility": ev.status,
                        "Method": ev.match_type,
                        "Sections": ", ".join(ev.sections) if ev.sections else "None",
                        "GitHub": gh_badge,
                    }
                )
            st.dataframe(
                pd.DataFrame(skill_table_rows),
                width="stretch",
                hide_index=True,
                height=410,
            )
        else:
            if priority_df.empty:
                st.success(
                    f"🎉 Zero missing skills for **{selected_role}**! You meet every required skill."
                )
            else:
                project_lookup = datasets.projects.set_index("skill").to_dict(
                    orient="index"
                )
                merged_rows = []
                for _, row in priority_df.iterrows():
                    sk = row["Skill"]
                    proj = project_lookup.get(sk, {})
                    merged_rows.append(
                        {
                            "Missing Skill": sk,
                            "Priority": row["Priority"],
                            "Weight": row["Role Weight"],
                            "Demand": f"{row['Roles Requiring']}/12",
                            "Gain": f"+{row['Individual Score Gain (%)']}%",
                            "Hours": f"{row['Est. Hours']}h",
                            "Mini-Project Idea": proj.get(
                                "project_title", "Practice Project"
                            ),
                            "What to Build": proj.get("project_description", ""),
                        }
                    )
                st.dataframe(
                    pd.DataFrame(merged_rows),
                    width="stretch",
                    hide_index=True,
                    height=410,
                )


@st.fragment
def _render_what_if_tab(
    selected_role: str,
    active_match: RoleMatchResult,
    priority_df: pd.DataFrame,
    datasets: SkillMatchDatasets,
) -> None:
    """Interactive What-If Skill Simulator Bento layout."""
    with st.container(border=True):
        _section_header("🧪", f"What-If Skill Simulator — {selected_role}", tone="indigo")
        if not active_match.missing_skills:
            st.success(
                f"You already match 100% of required skills for **{selected_role}**!"
            )
            return

        top_skill_row = priority_df.iloc[0]
        st.success(
            f"🏆 **Highest-Impact Skill to Learn First:** `{top_skill_row['Skill']}` "
            f"(+**{top_skill_row['Individual Score Gain (%)']}%** match score gain, "
            f"Priority: **{top_skill_row['Priority']}**, ~{top_skill_row['Est. Hours']} hrs)"
        )

        selected_sim_skills = st.multiselect(
            "Select missing skills you plan to learn:",
            options=priority_df["Skill"].tolist(),
            default=[top_skill_row["Skill"]],
        )

        before_s, after_s, delta_s = simulate_what_if(
            selected_role,
            active_match.matched_skills,
            selected_sim_skills,
            datasets,
        )

        m1, m2, m3 = st.columns(3)
        m1.metric("Current Score", f"{before_s:.1f}%")
        m2.metric("Projected Score (After)", f"{after_s:.1f}%", f"+{delta_s:.1f}%")
        m3.metric("Score Transformation", f"{before_s:.1f}% → {after_s:.1f}%")
        st.progress(min(int(round(after_s)), 100))

    col_w1, col_w2 = st.columns([1.2, 1])
    with col_w1:
        with st.container(border=True):
            _section_header("📊", "Single-Skill Impact Ranking", tone="emerald")
            st.plotly_chart(plot_what_if_gains(priority_df), width="stretch")
    with col_w2:
        with st.container(border=True):
            _section_header("📋", "Priority & Score Gain Table", tone="amber")
            st.dataframe(priority_df, width="stretch", hide_index=True, height=350)


@st.fragment
def _render_roadmap_tab(
    selected_role: str,
    active_match: RoleMatchResult,
    evidence_map: Dict[str, SkillEvidence],
    priority_df: pd.DataFrame,
    datasets: SkillMatchDatasets,
    graph,
) -> None:
    """Interactive Prerequisite-Aware Roadmap & Readiness Predictor Bento layout."""
    learned_skills: Set[str] = {
        s for s, ev in evidence_map.items() if ev.status != "Missing"
    }

    with st.container(border=True):
        _section_header(
            "🗺️", f"Readiness Predictor & Study Schedule — {selected_role}", tone="emerald"
        )
        col_r1, col_r2 = st.columns(2)
        with col_r1:
            hours_per_day = st.slider(
                "Hours available per day for learning:",
                min_value=0.5,
                max_value=8.0,
                value=2.0,
                step=0.5,
            )
        with col_r2:
            default_target = date.today() + timedelta(days=30)
            target_start_date = st.date_input(
                "Target internship start date:",
                value=default_target,
                min_value=date.today(),
            )

        roadmap_steps = generate_weekly_roadmap(
            role_name=selected_role,
            missing_role_skills=active_match.missing_skills,
            learned_skills=learned_skills,
            priority_df=priority_df,
            datasets=datasets,
            hours_per_week=hours_per_day * 7.0,
        )

        prediction = predict_readiness_date(
            roadmap_steps=roadmap_steps,
            priority_df=priority_df,
            hours_per_day=hours_per_day,
            target_date=target_start_date,
        )

        if not roadmap_steps:
            st.success(
                f"🎉 You are already ready for **{selected_role}** today ({date.today().strftime('%b %d, %Y')})!"
            )
        else:
            date_str = prediction.predicted_date.strftime("%b %d, %Y")
            p1, p2, p3 = st.columns(3)
            p1.metric("Total Learning Hours", f"{prediction.total_hours} hrs")
            p2.metric("Days Required", f"{prediction.days_needed} days")
            p3.metric("Predicted Ready Date", date_str)

            st.info(
                f"📅 **At {prediction.hours_per_day:.1f} hrs/day, you will be "
                f"internship-ready by {date_str}.**"
            )

            if not prediction.is_realistic:
                st.warning(
                    f"⚠️ **Unrealistic Deadline Warning:** Your target date "
                    f"({prediction.target_date.strftime('%b %d, %Y')}) is "
                    f"**{prediction.days_over_budget} day(s) earlier** than your predicted "
                    f"readiness date."
                )
                if prediction.suggested_drops:
                    st.error(
                        f"✂️ **Suggested low-priority skills to drop to hit your deadline:** "
                        f"{', '.join(prediction.suggested_drops)} "
                        f"(saves **{prediction.hours_saved} hrs** → new ready date: "
                        f"**{prediction.adjusted_date.strftime('%b %d, %Y')}**)"
                    )
                    if prediction.adjusted_date > prediction.target_date:
                        st.info(
                            "Even after dropping low-priority skills, remaining core/prerequisite "
                            "hours exceed your target date—consider increasing daily study hours."
                        )
                else:
                    st.warning(
                        "Consider increasing your daily study hours or pushing back the "
                        "target start date because remaining skills are critical or core prerequisites."
                    )

    if roadmap_steps:
        with st.container(border=True):
            _section_header(
                "📅", "Topological Week-by-Week Study Plan (Prerequisites First)", tone="indigo"
            )
            roadmap_rows = [
                {
                    "Order": step.order,
                    "Week": f"Week {step.week}",
                    "Skill": step.skill,
                    "Role Type": "Prerequisite Foundation"
                    if step.is_prerequisite_only
                    else "Target Role Skill",
                    "Priority": step.priority,
                    "Prerequisites": ", ".join(step.prerequisites)
                    if step.prerequisites
                    else "None",
                    "Est. Hours": f"{step.estimated_hours}h",
                    "Recommended Resource": f"{step.resource_title} ({step.resource_type})",
                    "Link": step.resource_url,
                }
                for step in roadmap_steps
            ]
            st.dataframe(
                pd.DataFrame(roadmap_rows),
                width="stretch",
                hide_index=True,
                column_config={"Link": st.column_config.LinkColumn("Resource URL")},
            )

    with st.container(border=True):
        _section_header("🕸️", "Interactive Skill Knowledge Graph", tone="amber")
        ordered_needed, target_set = collect_required_learning_nodes(
            graph, active_match.missing_skills, learned_skills
        )
        prereq_only_set = set(ordered_needed) - target_set
        st.plotly_chart(
            plot_skill_knowledge_graph(
                graph=graph,
                learned_skills=learned_skills,
                missing_skills=target_set,
                prereq_skills=prereq_only_set,
            ),
            width="stretch",
        )


@st.fragment
def _render_progress_tab(role_names: List[str]) -> None:
    """SQLite Progress Tracker inside a frosted Bento panel."""
    with st.container(border=True):
        _section_header("📈", "Resume Progress Tracker (SQLite)", tone="emerald")
        filter_role = st.selectbox(
            "Filter history by role:",
            options=["All Roles"] + role_names,
            index=0,
        )
        history_df = load_history(filter_role)

        if history_df.empty:
            st.info(
                "No saved analyses yet. Analyze a resume or re-upload an updated resume "
                "to track your match score progress over time."
            )
            return

        st.plotly_chart(plot_progress_history(history_df), width="stretch")
        st.dataframe(
            history_df.sort_values("id", ascending=False),
            width="stretch",
            hide_index=True,
        )

        if st.button("🗑️ Clear Progress History"):
            clear_history()
            st.session_state.saved_snapshots.clear()
            st.rerun()


@st.fragment
def _render_interview_tab(
    selected_role: str,
    active_match: RoleMatchResult,
    role_req_skills: List[str],
    evidence_map: Dict[str, SkillEvidence],
    datasets: SkillMatchDatasets,
) -> None:
    """Mock Interview Prep inside a frosted Bento panel."""
    with st.container(border=True):
        _section_header("🎤", f"Mock Interview Questions — {selected_role}", tone="amber")
        q_filter = st.radio(
            "Generate 3 mock interview questions per skill for:",
            options=["Missing Skills", "Matched Skills", "All Role Skills"],
            horizontal=True,
        )

        if q_filter == "Missing Skills":
            pool_skills = active_match.missing_skills
        elif q_filter == "Matched Skills":
            pool_skills = active_match.matched_skills
        else:
            pool_skills = role_req_skills

        if not pool_skills:
            st.info(f"No skills in the '{q_filter}' bucket for {selected_role}.")
            return

        chosen_skills = st.multiselect(
            "Select specific skills (or keep all):",
            options=pool_skills,
            default=pool_skills[:3],
        )
        q_df = datasets.questions

        for sk in chosen_skills:
            ev = evidence_map.get(sk)
            badge = ev.status if ev else "Unknown"
            st.markdown(
                f'<h4><span class="emoji-3d-inline">🔹</span>{html.escape(sk)} '
                f'<span class="badge badge-proven">{html.escape(badge)}</span></h4>',
                unsafe_allow_html=True,
            )
            sk_qs = q_df[q_df["skill"] == sk].head(3)
            if sk_qs.empty:
                st.write("No questions available for this skill yet.")
                continue
            for idx, (_, q_row) in enumerate(sk_qs.iterrows(), start=1):
                with st.expander(f"Q{idx} [{q_row['difficulty']}]: {q_row['question']}"):
                    st.markdown(f"**Key Points to Cover:** {q_row['key_points']}")


# ---------------------------------------------------------------------------
# Main Application Flow
# ---------------------------------------------------------------------------
def main() -> None:
    init_db()
    datasets = get_datasets()
    embedder = get_embedder()
    skill_catalog = get_skill_catalog()
    role_profiles = get_role_profiles()
    skill_graph = get_skill_graph()

    if embedder is None:
        st.warning(
            "Sentence-Transformer (`all-MiniLM-L6-v2`) could not be loaded; "
            "falling back to dictionary + TF-IDF matching."
        )

    if "saved_snapshots" not in st.session_state:
        st.session_state.saved_snapshots = set()
    if "github_result" not in st.session_state:
        st.session_state.github_result = None
    if "analysis_cache" not in st.session_state:
        st.session_state.analysis_cache = {}

    # -----------------------------------------------------------------------
    # Sidebar: Resume Input, Role Selector & GitHub Verification
    # -----------------------------------------------------------------------
    with st.sidebar:
        st.markdown(
            '<div style="display:flex;align-items:center;gap:10px;margin-bottom:6px;">'
            '<span class="medallion-3d">🎯</span>'
            '<div><div style="font-weight:700;font-size:1.12rem;color:#F8FAFC;">SkillMatch AI</div>'
            '<div style="font-size:0.75rem;color:#94A3B8;">Career &amp; Gap Intelligence</div></div>'
            "</div>",
            unsafe_allow_html=True,
        )
        st.divider()

        st.markdown('<span class="emoji-3d-inline">📄</span> **1. Upload Resume**', unsafe_allow_html=True)
        uploaded_file = st.file_uploader(
            "Upload PDF or TXT resume",
            type=["pdf", "txt"],
            help="PDF text is extracted using pdfplumber and cached automatically.",
            label_visibility="collapsed",
        )

        sample_map = _get_sample_resumes()
        sample_options = ["None (use uploaded file)"] + list(sample_map.keys())
        selected_sample = st.selectbox(
            "Or try a built-in sample resume:",
            options=sample_options,
            index=1 if uploaded_file is None and len(sample_options) > 1 else 0,
        )

        st.divider()
        st.markdown('<span class="emoji-3d-inline">🧭</span> **2. Target Internship Role**', unsafe_allow_html=True)
        role_names = datasets.get_role_names()
        selected_role = st.selectbox(
            "Select target role",
            options=role_names,
            index=0,
            label_visibility="collapsed",
        )

        st.divider()
        st.markdown('<span class="emoji-3d-inline">🐙</span> **3. GitHub Verification (Optional)**', unsafe_allow_html=True)
        gh_username = st.text_input(
            "GitHub Username",
            placeholder="e.g., torvalds or octocat",
            help="Calls the free public GitHub API (no API key needed) to verify repo languages & topics.",
        )
        if st.button("Verify GitHub Skills", width="stretch"):
            with st.spinner("Scanning public GitHub repositories..."):
                st.session_state.github_result = verify_github_skills(
                    gh_username, datasets
                )

        if st.session_state.github_result is not None:
            gh = st.session_state.github_result
            if gh.success:
                st.success(gh.message)
                if gh.verified_skills:
                    st.caption("Verified: " + ", ".join(sorted(gh.verified_skills)))
            else:
                st.warning(gh.message)

    # -----------------------------------------------------------------------
    # Resolve Active Resume Text (Cached)
    # -----------------------------------------------------------------------
    resume_name = ""
    raw_text = ""

    if uploaded_file is not None:
        resume_name = uploaded_file.name
        raw_text = extract_text_cached(uploaded_file.getvalue(), resume_name)
    elif selected_sample != "None (use uploaded file)" and selected_sample in sample_map:
        resume_name = selected_sample
        sample_path = sample_map[selected_sample]
        with open(sample_path, "rb") as f:
            raw_text = extract_text_cached(f.read(), resume_name)

    active_pill = (
        f'<span class="hero-pill">📄 {html.escape(resume_name)}</span>'
        if resume_name
        else '<span class="hero-pill">📄 No resume loaded</span>'
    )
    role_pill = f'<span class="hero-pill accent">🎯 {html.escape(selected_role)}</span>'
    st.markdown(
        f"""
        <div class="hero-banner">
            <div class="hero-left">
                {_hero_svg_emblem()}
                <div>
                    <div class="hero-title">SkillMatch AI</div>
                    <div class="hero-subtitle">
                        Frosted Career Intelligence · Claimed vs. Proven Credibility · What-If Simulator · Topological Roadmap
                    </div>
                </div>
            </div>
            <div class="hero-pills">
                {active_pill}
                {role_pill}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not raw_text.strip():
        st.info(
            "👈 Upload a PDF/TXT resume or select one of the built-in sample resumes "
            "in the sidebar to begin."
        )
        return

    # -----------------------------------------------------------------------
    # Cached Core NLP Analysis Pipeline
    # -----------------------------------------------------------------------
    text_hash = hashlib.md5(raw_text.encode("utf-8")).hexdigest()[:12]
    if text_hash not in st.session_state.analysis_cache:
        parsed_resume = parse_resume_text(raw_text)
        base_evidence_map: Dict[str, SkillEvidence] = extract_all_skills(
            parsed_resume,
            datasets,
            embedder=embedder,
            precomputed_skill_catalog=skill_catalog,
        )
        role_matches: List[RoleMatchResult] = compute_role_matches(
            parsed_resume,
            datasets,
            base_evidence_map,
            embedder=embedder,
            precomputed_role_profiles=role_profiles,
        )
        st.session_state.analysis_cache[text_hash] = (
            parsed_resume,
            base_evidence_map,
            role_matches,
        )
    else:
        parsed_resume, base_evidence_map, role_matches = st.session_state.analysis_cache[
            text_hash
        ]

    evidence_map: Dict[str, SkillEvidence] = copy.deepcopy(base_evidence_map)
    gh_res = st.session_state.github_result
    if gh_res and gh_res.success:
        for skill in gh_res.verified_skills:
            if skill in evidence_map:
                evidence_map[skill].github_verified = True

    with st.sidebar:
        detected_cnt = sum(1 for ev in evidence_map.values() if ev.status != "Missing")
        st.markdown(
            f'<div class="sidebar-stat-box">'
            f'<b>Parsed Resume:</b> {len(parsed_resume.lines)} lines · '
            f'{len(parsed_resume.bullets)} bullets · '
            f'<b>{detected_cnt}</b> skills detected'
            f"</div>",
            unsafe_allow_html=True,
        )

    role_map = {r.role: r for r in role_matches}
    active_match = role_map[selected_role]
    best_fit = max(role_matches, key=lambda r: r.match_score)

    role_req_skills = datasets.roles[datasets.roles["role"] == selected_role][
        "skill"
    ].tolist()
    credibility_score, cred_counts = compute_credibility_score(
        evidence_map, role_skills=role_req_skills
    )
    priority_df = rank_missing_skills(
        selected_role, active_match.missing_skills, datasets
    )

    snapshot_key = (resume_name, text_hash, selected_role)
    if snapshot_key not in st.session_state.saved_snapshots:
        save_analysis(
            resume_name=resume_name,
            role=selected_role,
            match_score=active_match.match_score,
            credibility_score=credibility_score,
            tfidf_score=active_match.tfidf_score,
            semantic_score=active_match.semantic_score,
            matched_count=len(active_match.matched_skills),
            missing_count=len(active_match.missing_skills),
        )
        st.session_state.saved_snapshots.add(snapshot_key)

    # -----------------------------------------------------------------------
    # Top Navigation Tabs
    # -----------------------------------------------------------------------
    tab_analyze, tab_whatif, tab_roadmap, tab_progress, tab_interview = st.tabs(
        ["🎯 Analyze", "🧪 What-If", "🗺️ Roadmap", "📈 Progress", "🎤 Interview Prep"]
    )

    # =======================================================================
    # TAB 1: FROSTED GLASS BENTO DASHBOARD
    # =======================================================================
    with tab_analyze:
        # Row 1: Top Frosted KPI Bento Strip + Quick Snapshot Trigger
        c1, c2, c3, c4 = st.columns(4)
        c1.metric(
            "Role Match Score",
            f"{active_match.match_score:.1f}%",
            f"{len(active_match.matched_skills)}/{len(role_req_skills)} skills",
        )
        c2.metric(
            "Resume Credibility Score",
            f"{credibility_score:.1f}%",
            f"{cred_counts['Proven']} Proven · {cred_counts['Weak']} Weak",
        )
        c3.metric(
            "Best-Fit Role",
            best_fit.role,
            f"{best_fit.match_score:.1f}% match",
        )
        c4.metric(
            "Semantic vs TF-IDF",
            f"{active_match.semantic_score:.1f}%",
            f"TF-IDF: {active_match.tfidf_score:.1f}%",
        )

        act_col1, act_col2 = st.columns([3, 1])
        with act_col1:
            st.caption(
                f"Active analysis: **`{resume_name}`** → **{selected_role}** · "
                f"Missing skills: **{len(active_match.missing_skills)}**"
            )
        with act_col2:
            if st.button("💾 Save Snapshot", width="stretch"):
                save_analysis(
                    resume_name=resume_name,
                    role=selected_role,
                    match_score=active_match.match_score,
                    credibility_score=credibility_score,
                    tfidf_score=active_match.tfidf_score,
                    semantic_score=active_match.semantic_score,
                    matched_count=len(active_match.matched_skills),
                    missing_count=len(active_match.missing_skills),
                )
                st.toast("Snapshot saved to SQLite Progress Tracker!", icon="✅")

        # Row 2: Middle Bento Split (Intelligence Chart Card + Gap/Credibility Matrix Card)
        bento_mid_left, bento_mid_right = st.columns([1.15, 1])
        with bento_mid_left:
            _render_intelligence_bento(role_matches, selected_role, evidence_map)
        with bento_mid_right:
            _render_skill_matrix_bento(selected_role, priority_df, evidence_map, datasets)

        # Row 3: Bottom Bento Split (Evidence Highlighting Card + Bullet Coach & Raw Text Card)
        bento_bot_left, bento_bot_right = st.columns([1.1, 1])
        with bento_bot_left:
            with st.container(border=True):
                _section_header("🔎", "Resume Evidence Spotlight", tone="indigo")
                matched_role_evs = [
                    evidence_map[s]
                    for s in active_match.matched_skills
                    if s in evidence_map
                ]
                other_detected_evs = [
                    ev
                    for s, ev in evidence_map.items()
                    if ev.status != "Missing" and s not in active_match.matched_skills
                ]

                if not matched_role_evs:
                    st.warning("No required skills for this role were detected in the resume.")
                else:
                    for ev in matched_role_evs:
                        status_cls = (
                            "badge-proven" if ev.status == "Proven" else "badge-weak"
                        )
                        gh_html = (
                            '<span class="badge badge-github">GitHub-verified</span>'
                            if ev.github_verified
                            else ""
                        )
                        sem_html = (
                            '<span class="badge badge-semantic">Semantic Match</span>'
                            if ev.match_type == "Semantic"
                            else ""
                        )
                        st.markdown(
                            f"**{ev.skill}** "
                            f'<span class="badge {status_cls}">{ev.status}</span>'
                            f"{sem_html}{gh_html}",
                            unsafe_allow_html=True,
                        )
                        for line_num, sec, line_txt, phrase, sim in ev.matched_lines:
                            highlighted = _highlight_phrase_in_line(
                                line_txt, phrase, ev.match_type
                            )
                            sim_note = (
                                f" · cosine={sim:.2f}"
                                if ev.match_type == "Semantic"
                                else ""
                            )
                            st.markdown(
                                f'<div class="evidence-card">'
                                f"<small><b>Line {line_num}</b> · Section: <i>{html.escape(sec)}</i>{sim_note}</small><br>"
                                f"{highlighted}"
                                f"</div>",
                                unsafe_allow_html=True,
                            )

                if other_detected_evs:
                    with st.expander(
                        f"View {len(other_detected_evs)} additional detected skills outside {selected_role}"
                    ):
                        for ev in other_detected_evs:
                            st.write(
                                f"- **{ev.skill}** ({ev.status}, {ev.match_type}) — Sections: {', '.join(ev.sections)}"
                            )

        with bento_bot_right:
            with st.container(border=True):
                _section_header("✍️", "Resume Bullet Coach & Raw Text", tone="amber")
                bullet_feedback = analyze_bullets(parsed_resume.bullets)
                if not bullet_feedback:
                    st.info(
                        "No bulleted lines (`-`, `•`, `*`) detected in this resume. "
                        "Add bullet points under Projects/Experience to receive rewrite tips."
                    )
                else:
                    weak_first = sorted(
                        bullet_feedback,
                        key=lambda b: {"Weak": 0, "Needs Polish": 1, "Strong": 2}[
                            b.quality
                        ],
                    )
                    for item in weak_first:
                        icon = (
                            "🔴"
                            if item.quality == "Weak"
                            else "🟡" if item.quality == "Needs Polish" else "🟢"
                        )
                        with st.expander(
                            f"{icon} [{item.quality}] ({item.section}) {item.original[:68]}"
                        ):
                            st.write(f"**Original:** {item.original}")
                            if item.issues:
                                st.write("**Issues detected:**")
                                for issue in item.issues:
                                    st.write(f"- {issue}")
                                st.success(
                                    f"**Suggested rewrite pattern:** {item.suggested_rewrite}"
                                )
                            else:
                                st.success(item.suggested_rewrite)

                with st.expander("📄 View Extracted Raw Resume Text"):
                    st.text(raw_text)

    # =======================================================================
    # TAB 2: WHAT-IF SKILL SIMULATOR (Fragment)
    # =======================================================================
    with tab_whatif:
        _render_what_if_tab(selected_role, active_match, priority_df, datasets)

    # =======================================================================
    # TAB 3: PREREQUISITE-AWARE ROADMAP & READINESS PREDICTOR (Fragment)
    # =======================================================================
    with tab_roadmap:
        _render_roadmap_tab(
            selected_role,
            active_match,
            evidence_map,
            priority_df,
            datasets,
            skill_graph,
        )

    # =======================================================================
    # TAB 4: PROGRESS TRACKER (SQLite Fragment)
    # =======================================================================
    with tab_progress:
        _render_progress_tab(role_names)

    # =======================================================================
    # TAB 5: INTERVIEW PREP (Fragment)
    # =======================================================================
    with tab_interview:
        _render_interview_tab(
            selected_role, active_match, role_req_skills, evidence_map, datasets
        )


if __name__ == "__main__":
    main()
