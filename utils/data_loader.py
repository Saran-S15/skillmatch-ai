"""
Data loading utilities for SkillMatch AI.

Reads all structured CSV datasets from the `data/` directory into clean
pandas DataFrames and helper lookup dictionaries.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List

import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")


@dataclass
class SkillMatchDatasets:
    """Container holding all CSV tables used across the application."""

    skills: pd.DataFrame
    roles: pd.DataFrame
    skill_graph: pd.DataFrame
    skill_hours: pd.DataFrame
    learning_resources: pd.DataFrame
    projects: pd.DataFrame
    questions: pd.DataFrame

    def get_role_names(self) -> List[str]:
        """Return ordered list of unique internship roles."""
        return list(dict.fromkeys(self.roles["role"].tolist()))

    def get_skill_aliases(self) -> Dict[str, List[str]]:
        """Map each canonical skill name to its lowercase alias list."""
        alias_map: Dict[str, List[str]] = {}
        for _, row in self.skills.iterrows():
            raw_aliases = str(row.get("aliases", "")).split("|")
            cleaned = [a.strip().lower() for a in raw_aliases if a.strip()]
            # Always include the canonical name itself
            canonical_lower = str(row["skill"]).strip().lower()
            if canonical_lower not in cleaned:
                cleaned.insert(0, canonical_lower)
            alias_map[str(row["skill"]).strip()] = cleaned
        return alias_map

    def get_hours_map(self) -> Dict[str, int]:
        """Map each skill to its estimated learning hours."""
        return {
            str(row["skill"]).strip(): int(row["estimated_hours"])
            for _, row in self.skill_hours.iterrows()
        }


def load_datasets(data_dir: str = DATA_DIR) -> SkillMatchDatasets:
    """Load all CSV knowledge files from `data_dir`."""
    return SkillMatchDatasets(
        skills=pd.read_csv(os.path.join(data_dir, "skills.csv")),
        roles=pd.read_csv(os.path.join(data_dir, "roles.csv")),
        skill_graph=pd.read_csv(os.path.join(data_dir, "skill_graph.csv")),
        skill_hours=pd.read_csv(os.path.join(data_dir, "skill_hours.csv")),
        learning_resources=pd.read_csv(
            os.path.join(data_dir, "learning_resources.csv")
        ),
        projects=pd.read_csv(os.path.join(data_dir, "projects.csv")),
        questions=pd.read_csv(os.path.join(data_dir, "questions.csv")),
    )
