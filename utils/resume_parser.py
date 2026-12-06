"""
Resume parsing and section detection utilities for SkillMatch AI.

Supports PDF uploads (via pdfplumber) and plain TXT uploads, splits text
into lines, detects standard resume sections (Skills, Projects, Experience,
Education, Certifications), and extracts bullet points for improvement tips.
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass
from typing import Dict, List, Tuple

import pdfplumber

# Keywords used to classify resume section headings
SECTION_KEYWORDS: Dict[str, List[str]] = {
    "Skills": [
        "skills",
        "technical skills",
        "core competencies",
        "technologies",
        "tech stack",
        "tools & technologies",
        "programming languages",
    ],
    "Projects": [
        "projects",
        "academic projects",
        "personal projects",
        "key projects",
        "selected projects",
        "capstone",
    ],
    "Experience": [
        "experience",
        "work experience",
        "internship",
        "internships",
        "employment",
        "professional experience",
        "work history",
    ],
    "Education": [
        "education",
        "academic background",
        "qualifications",
        "degree",
        "university",
    ],
    "Certifications": [
        "certifications",
        "certificates",
        "licenses & certifications",
        "courses",
        "achievements",
        "awards",
    ],
    "Summary": [
        "summary",
        "objective",
        "profile",
        "about me",
        "career objective",
    ],
}


@dataclass
class ResumeLine:
    """Represents a single line of resume text along with its detected section."""

    line_number: int
    text: str
    section: str


@dataclass
class ParsedResume:
    """Structured output produced after parsing a PDF or TXT resume."""

    raw_text: str
    lines: List[ResumeLine]
    sections: Dict[str, List[str]]
    bullets: List[Tuple[str, str]]  # (section, bullet_text)


def extract_text_from_bytes(file_bytes: bytes, filename: str) -> str:
    """
    Extract plain text from an uploaded PDF or TXT file.

    Uses `pdfplumber` for `.pdf` files and UTF-8/latin-1 decoding for `.txt`.
    """
    lower_name = filename.lower().strip()
    if lower_name.endswith(".pdf"):
        pages_text: List[str] = []
        with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
            for page in pdf.pages:
                page_txt = page.extract_text() or ""
                if page_txt.strip():
                    pages_text.append(page_txt)
        return "\n".join(pages_text).strip()

    # Fallback for TXT files
    try:
        return file_bytes.decode("utf-8").strip()
    except UnicodeDecodeError:
        return file_bytes.decode("latin-1", errors="replace").strip()


def _detect_section_heading(line: str) -> str | None:
    """
    Check whether a line looks like a resume section heading.

    Returns the canonical section name (e.g., 'Projects', 'Skills') or None.
    """
    cleaned = re.sub(r"[:|\-_=•*#]+", " ", line).strip().lower()
    cleaned = re.sub(r"\s+", " ", cleaned)
    if not cleaned or len(cleaned.split()) > 5:
        return None

    for section_name, keywords in SECTION_KEYWORDS.items():
        for kw in keywords:
            if cleaned == kw or cleaned.startswith(kw + " ") or cleaned.endswith(" " + kw):
                return section_name
    return None


def parse_resume_text(raw_text: str) -> ParsedResume:
    """
    Parse raw resume text into lines, section buckets, and bullet points.
    """
    lines: List[ResumeLine] = []
    sections: Dict[str, List[str]] = {
        "Summary": [],
        "Skills": [],
        "Projects": [],
        "Experience": [],
        "Education": [],
        "Certifications": [],
        "Other": [],
    }
    bullets: List[Tuple[str, str]] = []

    current_section = "Other"
    raw_lines = raw_text.splitlines()

    for idx, raw_line in enumerate(raw_lines, start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue

        detected_heading = _detect_section_heading(stripped)
        if detected_heading is not None:
            current_section = detected_heading
            # Keep heading line in lines list for traceability
            lines.append(ResumeLine(line_number=idx, text=stripped, section=current_section))
            continue

        lines.append(ResumeLine(line_number=idx, text=stripped, section=current_section))
        sections.setdefault(current_section, []).append(stripped)

        # Detect bullet points for the Resume Bullet Improver feature
        if re.match(r"^([\-•*▪◦]|\d+[.)])\s+", stripped):
            bullet_clean = re.sub(r"^([\-•*▪◦]|\d+[.)])\s+", "", stripped).strip()
            if len(bullet_clean.split()) >= 3:
                bullets.append((current_section, bullet_clean))

    return ParsedResume(
        raw_text=raw_text,
        lines=lines,
        sections=sections,
        bullets=bullets,
    )
