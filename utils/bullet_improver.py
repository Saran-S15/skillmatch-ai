"""
Rule-based Resume Bullet Improver for SkillMatch AI.

Audits project and experience bullet points for common recruiter red flags:
1. Missing quantifiable numbers/metrics/impact
2. Weak or passive opening verbs ('worked on', 'helped with', 'responsible for')
3. Overly long (> 28 words) or overly vague (< 6 words) bullets
Returns actionable suggestions and a concrete rewrite template.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Tuple

WEAK_STARTERS = (
    "worked on",
    "helped with",
    "helped in",
    "responsible for",
    "assisted with",
    "assisted in",
    "did ",
    "made ",
    "was part of",
    "involved in",
    "handled ",
    "learned ",
    "used ",
)

STRONG_VERBS = [
    "Engineered",
    "Built",
    "Automated",
    "Optimized",
    "Designed",
    "Implemented",
    "Deployed",
    "Analyzed",
]


@dataclass
class BulletFeedback:
    """Diagnostic review and rewrite suggestion for a single resume bullet."""

    section: str
    original: str
    issues: List[str]
    quality: str  # "Strong", "Needs Polish", or "Weak"
    suggested_rewrite: str


def analyze_bullets(bullets: List[Tuple[str, str]]) -> List[BulletFeedback]:
    """
    Evaluate a list of `(section, bullet_text)` tuples and return improvement tips.
    """
    feedback_list: List[BulletFeedback] = []

    for section, bullet in bullets:
        issues: List[str] = []
        lower = bullet.lower().strip()
        words = bullet.split()
        word_count = len(words)

        # Check 1: Weak opening verb / passive phrase
        matched_weak = next((w for w in WEAK_STARTERS if lower.startswith(w)), None)
        if matched_weak:
            issues.append(
                f"Starts with weak phrase ('{matched_weak.strip()}'); start with a strong action verb."
            )

        # Check 2: Missing numbers / quantifiable impact
        has_number = bool(re.search(r"\b\d+([.,]\d+)?(%|x|\+|ms|s|k|m|gb|mb)?\b", lower))
        if not has_number:
            issues.append(
                "No measurable impact or scale (add metrics like %, latency, dataset rows, or users)."
            )

        # Check 3: Length checks
        if word_count > 28:
            issues.append(
                f"Too long ({word_count} words); trim to 15-24 words for 6-second recruiter scans."
            )
        elif word_count < 6:
            issues.append(
                f"Too brief ({word_count} words); specify what you built, how, and the outcome."
            )

        if not issues:
            quality = "Strong"
            rewrite = "Looks solid! Keep the action verb, tech stack, and measurable outcome."
        else:
            quality = "Weak" if len(issues) >= 2 else "Needs Polish"
            rewrite = _build_rewrite_suggestion(bullet, matched_weak, has_number)

        feedback_list.append(
            BulletFeedback(
                section=section,
                original=bullet,
                issues=issues,
                quality=quality,
                suggested_rewrite=rewrite,
            )
        )

    return feedback_list


def _build_rewrite_suggestion(
    bullet: str, matched_weak: str | None, has_number: bool
) -> str:
    """Create a tailored rewrite pattern preserving the user's core topic."""
    core = bullet.strip().rstrip(".")
    if matched_weak:
        core = re.sub(
            rf"^{re.escape(matched_weak)}\s*", "", core, flags=re.IGNORECASE
        ).strip()
        verb = STRONG_VERBS[0]
        core = f"{verb} {core}"
    else:
        # Capitalize cleanly
        core = core[0].upper() + core[1:] if core else core

    if not has_number:
        return (
            f"{core}, improving <metric, e.g., accuracy/speed/efficiency> by <X%> "
            f"across <N records/users>."
        )
    if len(core.split()) > 28:
        trimmed = " ".join(core.split()[:20])
        return f"{trimmed}... (split secondary details into a separate concise bullet)."
    return f"{core} using <key tool/framework> to achieve <quantifiable result>."
