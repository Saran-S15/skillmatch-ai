"""
GitHub public profile & repository verifier for SkillMatch AI.

Calls the unauthenticated GitHub REST API (no API key required) to inspect
a candidate's public repository languages, topics, and descriptions, then maps
them back to canonical skills in `data/skills.csv` to mark them as
"GitHub-verified".
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Set

import requests

from utils.data_loader import SkillMatchDatasets


@dataclass
class GitHubVerificationResult:
    """Summary returned after querying a user's public GitHub repositories."""

    username: str
    success: bool
    message: str
    repo_count: int
    verified_skills: Set[str]
    repo_evidence: Dict[str, List[str]]  # skill -> list of repo names


def verify_github_skills(
    username: str,
    datasets: SkillMatchDatasets,
    timeout: int = 8,
) -> GitHubVerificationResult:
    """
    Query public GitHub repos for `username` and map languages/topics to skills.
    """
    clean_user = username.strip().lstrip("@")
    if not clean_user:
        return GitHubVerificationResult(
            username="",
            success=False,
            message="Please enter a valid GitHub username.",
            repo_count=0,
            verified_skills=set(),
            repo_evidence={},
        )

    url = f"https://api.github.com/users/{clean_user}/repos"
    headers = {"Accept": "application/vnd.github+json", "User-Agent": "SkillMatch-AI"}

    try:
        resp = requests.get(
            url,
            params={"per_page": 100, "sort": "updated"},
            headers=headers,
            timeout=timeout,
        )
    except requests.RequestException as exc:
        return GitHubVerificationResult(
            username=clean_user,
            success=False,
            message=f"Network error contacting GitHub API: {exc}",
            repo_count=0,
            verified_skills=set(),
            repo_evidence={},
        )

    if resp.status_code == 404:
        return GitHubVerificationResult(
            username=clean_user,
            success=False,
            message=f"GitHub user '{clean_user}' was not found.",
            repo_count=0,
            verified_skills=set(),
            repo_evidence={},
        )
    if resp.status_code == 403:
        return GitHubVerificationResult(
            username=clean_user,
            success=False,
            message="GitHub API rate limit reached. Try again in a few minutes.",
            repo_count=0,
            verified_skills=set(),
            repo_evidence={},
        )
    if resp.status_code != 200:
        return GitHubVerificationResult(
            username=clean_user,
            success=False,
            message=f"GitHub API returned status {resp.status_code}.",
            repo_count=0,
            verified_skills=set(),
            repo_evidence={},
        )

    repos = resp.json()
    if not isinstance(repos, list):
        return GitHubVerificationResult(
            username=clean_user,
            success=False,
            message="Unexpected response format from GitHub API.",
            repo_count=0,
            verified_skills=set(),
            repo_evidence={},
        )

    alias_map = datasets.get_skill_aliases()
    verified_skills: Set[str] = set()
    repo_evidence: Dict[str, List[str]] = {}

    # Extra language-to-skill mappings from GitHub language tags
    language_bonus_map = {
        "python": "Python",
        "javascript": "JavaScript",
        "typescript": "TypeScript",
        "html": "HTML/CSS",
        "css": "HTML/CSS",
        "dart": "Flutter",
        "shell": "Linux",
        "dockerfile": "Docker",
    }

    for repo in repos:
        if repo.get("fork"):
            # Skip forked repos so verification reflects original work
            continue

        repo_name = str(repo.get("name") or "")
        language = str(repo.get("language") or "").strip().lower()
        topics = [str(t).strip().lower() for t in (repo.get("topics") or [])]
        description = str(repo.get("description") or "").lower()
        combined_text = " ".join([repo_name.lower(), language, " ".join(topics), description])

        # Direct GitHub language match
        if language in language_bonus_map:
            mapped_skill = language_bonus_map[language]
            verified_skills.add(mapped_skill)
            repo_evidence.setdefault(mapped_skill, [])
            if repo_name not in repo_evidence[mapped_skill]:
                repo_evidence[mapped_skill].append(repo_name)

        # Match aliases across repo metadata (topics, name, description)
        for skill, aliases in alias_map.items():
            for alias in aliases:
                if len(alias) <= 2 and alias not in topics and alias != language:
                    continue
                if alias in topics or f" {alias} " in f" {combined_text} ":
                    verified_skills.add(skill)
                    repo_evidence.setdefault(skill, [])
                    if repo_name not in repo_evidence[skill]:
                        repo_evidence[skill].append(repo_name)
                    break

    non_fork_count = sum(1 for r in repos if not r.get("fork"))
    if non_fork_count == 0:
        msg = f"Found user '{clean_user}', but no original public repositories were detected."
    else:
        msg = (
            f"Scanned {non_fork_count} public repo(s) for @{clean_user} "
            f"and GitHub-verified {len(verified_skills)} skill(s)."
        )

    return GitHubVerificationResult(
        username=clean_user,
        success=True,
        message=msg,
        repo_count=non_fork_count,
        verified_skills=verified_skills,
        repo_evidence=repo_evidence,
    )
