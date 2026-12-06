"""
Skill extraction, semantic matching, credibility scoring, and What-If engine.

Combines:
1. Dictionary/alias matching against `data/skills.csv`
2. TF-IDF + cosine similarity (scikit-learn)
3. Sentence-Transformer embeddings (`all-MiniLM-L6-v2`) + cosine similarity
4. Claimed vs. Proven skill credibility analysis
5. What-If skill simulation & individual impact ranking
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from utils.data_loader import SkillMatchDatasets
from utils.resume_parser import ParsedResume

# Sections where a skill counts as "Proven" (hands-on evidence)
PROVEN_SECTIONS = {"Projects", "Experience"}


@dataclass
class SkillEvidence:
    """Stores where and how a skill was detected in the resume."""

    skill: str
    category: str
    status: str  # "Proven", "Weak", or "Missing"
    match_type: str  # "Exact", "Semantic", "None"
    sections: List[str] = field(default_factory=list)
    # List of (line_number, section, line_text, matched_phrase, similarity)
    matched_lines: List[Tuple[int, str, str, str, float]] = field(
        default_factory=list
    )
    github_verified: bool = False


@dataclass
class RoleMatchResult:
    """Match metrics for a single internship role."""

    role: str
    match_score: float  # Weighted skill match score (0-100)
    tfidf_score: float  # TF-IDF cosine similarity (0-100)
    semantic_score: float  # all-MiniLM-L6-v2 cosine similarity (0-100)
    matched_skills: List[str]
    missing_skills: List[str]
    total_weight: int
    matched_weight: int


def _load_embedding_model(
    model_name: str = "all-MiniLM-L6-v2",
) -> Optional[SentenceTransformer]:
    """
    Load the SentenceTransformer model.

    Tries the local Hugging Face cache first so startups are instant offline,
    and falls back to downloading from Hugging Face Hub if not yet cached.
    """
    try:
        return SentenceTransformer(model_name, local_files_only=True)
    except Exception:
        try:
            return SentenceTransformer(model_name)
        except Exception:
            return None


def _compile_alias_pattern(alias: str) -> re.Pattern:
    """
    Build a regex pattern that matches an alias cleanly even if it contains
    punctuation like '.', '/', '+', or '&'.
    """
    escaped = re.escape(alias.strip().lower())
    # Use custom word boundaries so symbols like 'node.js' or 'ci/cd' match accurately
    return re.compile(rf"(?<![a-z0-9]){escaped}(?![a-z0-9])", re.IGNORECASE)


def _extract_exact_matches(
    parsed_resume: ParsedResume,
    datasets: SkillMatchDatasets,
) -> Dict[str, SkillEvidence]:
    """Scan every resume line for exact/alias matches from skills.csv."""
    alias_map = datasets.get_skill_aliases()
    category_map = dict(
        zip(datasets.skills["skill"].str.strip(), datasets.skills["category"].str.strip())
    )
    results: Dict[str, SkillEvidence] = {}

    # Pre-compile regex patterns for speed
    compiled_patterns: Dict[str, List[Tuple[str, re.Pattern]]] = {
        skill: [(alias, _compile_alias_pattern(alias)) for alias in aliases]
        for skill, aliases in alias_map.items()
    }

    for skill, patterns in compiled_patterns.items():
        matched_lines: List[Tuple[int, str, str, str, float]] = []
        sections_seen: List[str] = []

        for line in parsed_resume.lines:
            for alias, pattern in patterns:
                match = pattern.search(line.text)
                if match:
                    matched_phrase = match.group(0)
                    matched_lines.append(
                        (line.line_number, line.section, line.text, matched_phrase, 1.0)
                    )
                    if line.section not in sections_seen:
                        sections_seen.append(line.section)
                    break  # One alias match per line is enough

        if matched_lines:
            status = (
                "Proven"
                if any(sec in PROVEN_SECTIONS for sec in sections_seen)
                else "Weak"
            )
            results[skill] = SkillEvidence(
                skill=skill,
                category=category_map.get(skill, "General"),
                status=status,
                match_type="Exact",
                sections=sections_seen,
                matched_lines=matched_lines,
            )

    return results


def encode_skill_catalog(
    datasets: SkillMatchDatasets,
    embedder: Optional[SentenceTransformer],
) -> Optional[Tuple[List[str], List[str], np.ndarray]]:
    """
    Pre-encode all skill descriptions once so semantic matching only needs to
    encode the uploaded resume lines on new uploads.
    """
    if embedder is None or datasets.skills.empty:
        return None
    skill_names = datasets.skills["skill"].str.strip().tolist()
    skill_categories = datasets.skills["category"].str.strip().tolist()
    skill_descriptions = [
        f"{row['skill']}: {row['semantic_description']}"
        for _, row in datasets.skills.iterrows()
    ]
    skill_embeddings = embedder.encode(skill_descriptions, normalize_embeddings=True)
    return skill_names, skill_categories, skill_embeddings


def encode_role_profiles(
    datasets: SkillMatchDatasets,
    embedder: Optional[SentenceTransformer],
) -> Tuple[List[str], List[str], Optional[np.ndarray]]:
    """
    Build role profile documents and pre-encode their `all-MiniLM-L6-v2` vectors
    once at startup so role scoring avoids re-encoding 12 static role profiles.
    """
    role_names = datasets.get_role_names()
    role_texts = [_build_role_profile_text(r, datasets) for r in role_names]
    if embedder is None:
        return role_names, role_texts, None
    role_embeddings = embedder.encode(role_texts, normalize_embeddings=True)
    return role_names, role_texts, role_embeddings


def _augment_with_semantic_matches(
    parsed_resume: ParsedResume,
    datasets: SkillMatchDatasets,
    evidence_map: Dict[str, SkillEvidence],
    embedder: Optional[SentenceTransformer],
    similarity_threshold: float = 0.50,
    precomputed_skill_catalog: Optional[Tuple[List[str], List[str], np.ndarray]] = None,
) -> None:
    """
    Use `all-MiniLM-L6-v2` embeddings to detect skills described with related
    phrases (e.g., 'built REST APIs' matching 'Flask' or 'REST APIs' concepts)
    even when the exact keyword is missing.
    """
    if embedder is None or not parsed_resume.lines:
        return

    # Consider meaningful resume lines (at least 3 words)
    candidate_lines = [
        line for line in parsed_resume.lines if len(line.text.split()) >= 3
    ]
    if not candidate_lines:
        return

    if precomputed_skill_catalog is not None:
        all_names, all_cats, all_embs = precomputed_skill_catalog
        keep_indices = [i for i, s in enumerate(all_names) if s not in evidence_map]
        if not keep_indices:
            return
        skill_names = [all_names[i] for i in keep_indices]
        skill_categories = [all_cats[i] for i in keep_indices]
        skill_embeddings = all_embs[keep_indices]
    else:
        unmatched_df = datasets.skills[
            ~datasets.skills["skill"].str.strip().isin(evidence_map.keys())
        ]
        if unmatched_df.empty:
            return
        skill_names = unmatched_df["skill"].str.strip().tolist()
        skill_categories = unmatched_df["category"].str.strip().tolist()
        skill_descriptions = [
            f"{row['skill']}: {row['semantic_description']}"
            for _, row in unmatched_df.iterrows()
        ]
        skill_embeddings = embedder.encode(skill_descriptions, normalize_embeddings=True)

    line_texts = [line.text for line in candidate_lines]
    line_embeddings = embedder.encode(line_texts, normalize_embeddings=True)

    # Cosine similarity matrix: shape (num_skills, num_lines)
    sim_matrix = np.matmul(skill_embeddings, line_embeddings.T)

    for s_idx, skill in enumerate(skill_names):
        sims = sim_matrix[s_idx]
        best_line_idx = int(np.argmax(sims))
        best_sim = float(sims[best_line_idx])

        if best_sim >= similarity_threshold:
            # Collect up to 2 top supporting lines above threshold
            matching_indices = [
                i for i, score in enumerate(sims) if score >= similarity_threshold
            ]
            matching_indices.sort(key=lambda i: float(sims[i]), reverse=True)
            matching_indices = matching_indices[:2]

            matched_lines: List[Tuple[int, str, str, str, float]] = []
            sections_seen: List[str] = []
            for l_idx in matching_indices:
                line_obj = candidate_lines[l_idx]
                matched_lines.append(
                    (
                        line_obj.line_number,
                        line_obj.section,
                        line_obj.text,
                        line_obj.text,
                        round(float(sims[l_idx]), 3),
                    )
                )
                if line_obj.section not in sections_seen:
                    sections_seen.append(line_obj.section)

            status = (
                "Proven"
                if any(sec in PROVEN_SECTIONS for sec in sections_seen)
                else "Weak"
            )
            evidence_map[skill] = SkillEvidence(
                skill=skill,
                category=skill_categories[s_idx],
                status=status,
                match_type="Semantic",
                sections=sections_seen,
                matched_lines=matched_lines,
            )


def extract_all_skills(
    parsed_resume: ParsedResume,
    datasets: SkillMatchDatasets,
    embedder: Optional[SentenceTransformer] = None,
    semantic_threshold: float = 0.50,
    precomputed_skill_catalog: Optional[Tuple[List[str], List[str], np.ndarray]] = None,
) -> Dict[str, SkillEvidence]:
    """
    Run dictionary + semantic skill extraction and return a map for ALL
    skills in `data/skills.csv` (Proven, Weak, or Missing).
    """
    evidence_map = _extract_exact_matches(parsed_resume, datasets)
    _augment_with_semantic_matches(
        parsed_resume,
        datasets,
        evidence_map,
        embedder=embedder,
        similarity_threshold=semantic_threshold,
        precomputed_skill_catalog=precomputed_skill_catalog,
    )

    # Fill in remaining skills as Missing so every skill has an explicit entry
    for _, row in datasets.skills.iterrows():
        skill = str(row["skill"]).strip()
        if skill not in evidence_map:
            evidence_map[skill] = SkillEvidence(
                skill=skill,
                category=str(row["category"]).strip(),
                status="Missing",
                match_type="None",
            )

    return evidence_map


def _build_role_profile_text(role_name: str, datasets: SkillMatchDatasets) -> str:
    """
    Build a rich descriptive document for a role by combining its required skills
    (repeated proportionally to weight) and their semantic descriptions.
    """
    role_rows = datasets.roles[datasets.roles["role"] == role_name]
    desc_map = dict(
        zip(
            datasets.skills["skill"].str.strip(),
            datasets.skills["semantic_description"].astype(str),
        )
    )
    parts: List[str] = [f"{role_name} internship responsibilities and required skills:"]
    for _, row in role_rows.iterrows():
        skill = str(row["skill"]).strip()
        weight = int(row["weight"])
        # Repeat high-weight skills to reflect importance in TF-IDF
        parts.extend([skill] * weight)
        if skill in desc_map:
            parts.append(desc_map[skill])
    return " ".join(parts)


def compute_role_matches(
    parsed_resume: ParsedResume,
    datasets: SkillMatchDatasets,
    evidence_map: Dict[str, SkillEvidence],
    embedder: Optional[SentenceTransformer] = None,
    precomputed_role_profiles: Optional[
        Tuple[List[str], List[str], Optional[np.ndarray]]
    ] = None,
) -> List[RoleMatchResult]:
    """
    Compute match scores across all 12 internship roles using:
    - Weighted Skill Match Score (0-100)
    - TF-IDF + Cosine Similarity (0-100)
    - Sentence-Transformer (`all-MiniLM-L6-v2`) + Cosine Similarity (0-100)
    """
    if precomputed_role_profiles is not None:
        role_names, role_texts, role_embeddings = precomputed_role_profiles
    else:
        role_names = datasets.get_role_names()
        role_texts = [_build_role_profile_text(r, datasets) for r in role_names]
        role_embeddings = None

    resume_text = parsed_resume.raw_text.strip() or "empty resume"

    # 1. TF-IDF cosine similarity across all roles
    tfidf_vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    tfidf_matrix = tfidf_vectorizer.fit_transform([resume_text] + role_texts)
    tfidf_sims = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:])[0]

    # 2. Sentence-Transformer cosine similarity across all roles
    if embedder is not None:
        resume_vec = embedder.encode([resume_text], normalize_embeddings=True)
        if role_embeddings is None:
            role_embeddings = embedder.encode(role_texts, normalize_embeddings=True)
        sem_sims = np.matmul(resume_vec, role_embeddings.T)[0]
    else:
        sem_sims = np.zeros(len(role_names), dtype=float)

    results: List[RoleMatchResult] = []
    for idx, role_name in enumerate(role_names):
        role_rows = datasets.roles[datasets.roles["role"] == role_name]
        total_weight = int(role_rows["weight"].sum())
        matched_weight = 0
        matched_skills: List[str] = []
        missing_skills: List[str] = []

        for _, row in role_rows.iterrows():
            skill = str(row["skill"]).strip()
            weight = int(row["weight"])
            ev = evidence_map.get(skill)
            if ev and ev.status != "Missing":
                matched_skills.append(skill)
                matched_weight += weight
            else:
                missing_skills.append(skill)

        weighted_score = (
            round((matched_weight / total_weight) * 100.0, 1) if total_weight > 0 else 0.0
        )
        tfidf_score = round(float(max(0.0, tfidf_sims[idx])) * 100.0, 1)
        semantic_score = round(float(max(0.0, sem_sims[idx])) * 100.0, 1)

        results.append(
            RoleMatchResult(
                role=role_name,
                match_score=weighted_score,
                tfidf_score=tfidf_score,
                semantic_score=semantic_score,
                matched_skills=matched_skills,
                missing_skills=missing_skills,
                total_weight=total_weight,
                matched_weight=matched_weight,
            )
        )

    return results


def compute_credibility_score(
    evidence_map: Dict[str, SkillEvidence],
    role_skills: Optional[List[str]] = None,
) -> Tuple[float, Dict[str, int]]:
    """
    Calculate the Resume Credibility Score (0-100) from Claimed vs. Proven labels.

    - Proven (in Projects/Experience, or GitHub-verified) = 1.0 credit
    - Weak (only listed in Skills/Education/Certifications) = 0.35 credit
    If `role_skills` is provided, computes credibility for matched skills in that
    role; otherwise computes across all detected skills in the resume.
    """
    detected = [
        ev
        for skill, ev in evidence_map.items()
        if ev.status != "Missing" and (role_skills is None or skill in role_skills)
    ]

    # Fallback to all detected skills if the selected role currently has 0 matches
    if not detected and role_skills is not None:
        detected = [ev for ev in evidence_map.values() if ev.status != "Missing"]

    proven_count = sum(1 for ev in detected if ev.status == "Proven" or ev.github_verified)
    weak_count = sum(
        1 for ev in detected if ev.status == "Weak" and not ev.github_verified
    )

    if not detected:
        return 0.0, {"Proven": 0, "Weak": 0}

    credit = proven_count * 1.0 + weak_count * 0.35
    score = round((credit / len(detected)) * 100.0, 1)
    return score, {"Proven": proven_count, "Weak": weak_count}


def rank_missing_skills(
    role_name: str,
    missing_skills: List[str],
    datasets: SkillMatchDatasets,
) -> pd.DataFrame:
    """
    Rank missing skills by priority (Critical / Important / Nice-to-have)
    and individual What-If score gain for the selected role.
    """
    role_rows = datasets.roles[datasets.roles["role"] == role_name]
    total_weight = int(role_rows["weight"].sum())
    weight_map = dict(
        zip(role_rows["skill"].str.strip(), role_rows["weight"].astype(int))
    )

    # Count how many of the 12 roles require each skill
    freq_map = datasets.roles.groupby("skill")["role"].nunique().to_dict()
    hours_map = datasets.get_hours_map()

    records = []
    for skill in missing_skills:
        w = weight_map.get(skill, 1)
        freq = int(freq_map.get(skill, 1))
        score_gain = round((w / total_weight) * 100.0, 1) if total_weight > 0 else 0.0

        if w == 5 or (w >= 4 and freq >= 4):
            priority = "Critical"
        elif w >= 3 and (freq >= 3 or w == 4):
            priority = "Important"
        else:
            priority = "Nice-to-have"

        priority_score = round(w * 1.5 + freq * 0.6, 2)
        records.append(
            {
                "Skill": skill,
                "Role Weight": w,
                "Roles Requiring": freq,
                "Priority": priority,
                "Priority Score": priority_score,
                "Individual Score Gain (%)": score_gain,
                "Est. Hours": hours_map.get(skill, 15),
            }
        )

    df = pd.DataFrame(records)
    if not df.empty:
        df = df.sort_values(
            by=["Individual Score Gain (%)", "Priority Score"],
            ascending=[False, False],
        ).reset_index(drop=True)
    return df


def simulate_what_if(
    role_name: str,
    matched_skills: List[str],
    added_skills: List[str],
    datasets: SkillMatchDatasets,
) -> Tuple[float, float, float]:
    """
    Recompute match score if the user learns `added_skills`.

    Returns `(score_before, score_after, delta)`.
    """
    role_rows = datasets.roles[datasets.roles["role"] == role_name]
    total_weight = int(role_rows["weight"].sum())
    if total_weight == 0:
        return 0.0, 0.0, 0.0

    weight_map = dict(
        zip(role_rows["skill"].str.strip(), role_rows["weight"].astype(int))
    )
    matched_set: Set[str] = set(matched_skills)
    after_set: Set[str] = matched_set | set(added_skills)

    before_w = sum(weight_map.get(s, 0) for s in matched_set)
    after_w = sum(weight_map.get(s, 0) for s in after_set)

    before_score = round((before_w / total_weight) * 100.0, 1)
    after_score = round((after_w / total_weight) * 100.0, 1)
    return before_score, after_score, round(after_score - before_score, 1)


def generate_semantic_comparison_note(
    role_matches: List[RoleMatchResult],
    evidence_map: Dict[str, SkillEvidence],
) -> str:
    """
    Create a concise, resume-specific explanation comparing TF-IDF vs.
    `all-MiniLM-L6-v2` semantic embeddings.
    """
    semantic_only = [
        ev for ev in evidence_map.values() if ev.match_type == "Semantic"
    ]
    avg_tfidf = (
        sum(r.tfidf_score for r in role_matches) / len(role_matches)
        if role_matches
        else 0.0
    )
    avg_sem = (
        sum(r.semantic_score for r in role_matches) / len(role_matches)
        if role_matches
        else 0.0
    )

    best_sem = max(role_matches, key=lambda r: r.semantic_score)
    best_tfidf = max(role_matches, key=lambda r: r.tfidf_score)

    if semantic_only:
        examples = ", ".join(
            f'"{ev.matched_lines[0][3][:45]}..." -> {ev.skill}'
            if len(ev.matched_lines[0][3]) > 45
            else f'"{ev.matched_lines[0][3]}" -> {ev.skill}'
            for ev in semantic_only[:2]
            if ev.matched_lines
        )
        return (
            f"**`all-MiniLM-L6-v2` is more accurate for this resume** "
            f"(avg semantic score {avg_sem:.1f}% vs. TF-IDF {avg_tfidf:.1f}%). "
            f"TF-IDF relies strictly on exact token overlap, whereas sentence embeddings "
            f"captured {len(semantic_only)} semantic skill match(es) using related phrasing "
            f"({examples}). Top semantic fit: **{best_sem.role}** ({best_sem.semantic_score}%)."
        )

    return (
        f"**`all-MiniLM-L6-v2` captures broader role context better** "
        f"(avg semantic alignment {avg_sem:.1f}% vs. TF-IDF {avg_tfidf:.1f}%). "
        f"Because TF-IDF only counts exact shared words, it under-scores resumes that "
        f"describe projects in natural prose. Top TF-IDF role: **{best_tfidf.role}** "
        f"({best_tfidf.tfidf_score}%); top semantic role: **{best_sem.role}** ({best_sem.semantic_score}%)."
    )
