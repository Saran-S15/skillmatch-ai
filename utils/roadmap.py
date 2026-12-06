"""
Prerequisite-aware learning roadmap, knowledge graph builder, and readiness predictor.

Uses NetworkX to build a directed acyclic graph (DAG) of skills from
`data/skill_graph.csv`, sorts missing skills in topological order so
prerequisites always come first, builds a week-by-week plan with learning
resources, and predicts the internship-ready date from daily study hours.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Dict, List, Set, Tuple

import networkx as nx
import pandas as pd

from utils.data_loader import SkillMatchDatasets


@dataclass
class RoadmapStep:
    """One skill item inside the ordered learning roadmap."""

    order: int
    week: int
    skill: str
    is_prerequisite_only: bool
    priority: str
    estimated_hours: int
    prerequisites: List[str]
    resource_title: str
    resource_url: str
    resource_type: str


@dataclass
class ReadinessPrediction:
    """Output of the Readiness Date Predictor."""

    total_hours: int
    days_needed: int
    hours_per_day: float
    predicted_date: date
    target_date: date
    is_realistic: bool
    days_over_budget: int
    suggested_drops: List[str]
    hours_saved: int
    adjusted_date: date


def build_skill_graph(datasets: SkillMatchDatasets) -> nx.DiGraph:
    """
    Construct the directed skill prerequisite graph using NetworkX.

    Nodes are skills; directed edge (u -> v) means `u` is a prerequisite for `v`.
    """
    graph = nx.DiGraph()
    for _, row in datasets.skills.iterrows():
        graph.add_node(
            str(row["skill"]).strip(),
            category=str(row["category"]).strip(),
        )

    for _, row in datasets.skill_graph.iterrows():
        prereq = str(row["prerequisite"]).strip()
        skill = str(row["skill"]).strip()
        graph.add_edge(prereq, skill)

    return graph


def collect_required_learning_nodes(
    graph: nx.DiGraph,
    missing_role_skills: List[str],
    learned_skills: Set[str],
) -> Tuple[List[str], Set[str]]:
    """
    Find all missing role skills PLUS any unlearned transitive prerequisites
    needed to reach them, sorted in topological order.

    Returns `(ordered_skills_to_learn, target_missing_set)`.
    """
    target_set = set(missing_role_skills)
    needed: Set[str] = set(target_set)

    # Traverse predecessors backwards, stopping whenever a skill is already learned
    # so we don't tell the user to re-learn foundations of skills they already know.
    queue = list(missing_role_skills)
    visited: Set[str] = set(queue)
    while queue:
        current = queue.pop(0)
        if current not in graph:
            continue
        for prereq in graph.predecessors(current):
            if prereq not in learned_skills and prereq not in visited:
                visited.add(prereq)
                needed.add(prereq)
                queue.append(prereq)

    # Topological sort guarantees prerequisites appear before dependent skills
    topo_order = list(nx.topological_sort(graph))
    ordered_needed = [s for s in topo_order if s in needed]

    # Include any skill not present in graph edges just in case
    for s in missing_role_skills:
        if s not in ordered_needed:
            ordered_needed.append(s)

    return ordered_needed, target_set


def generate_weekly_roadmap(
    role_name: str,
    missing_role_skills: List[str],
    learned_skills: Set[str],
    priority_df: pd.DataFrame,
    datasets: SkillMatchDatasets,
    hours_per_week: float = 14.0,
) -> List[RoadmapStep]:
    """
    Generate a prerequisite-ordered, week-by-week learning roadmap.
    """
    graph = build_skill_graph(datasets)
    ordered_skills, target_set = collect_required_learning_nodes(
        graph, missing_role_skills, learned_skills
    )

    hours_map = datasets.get_hours_map()
    priority_map = (
        dict(zip(priority_df["Skill"], priority_df["Priority"]))
        if not priority_df.empty
        else {}
    )
    resource_lookup = datasets.learning_resources.set_index("skill").to_dict(
        orient="index"
    )

    steps: List[RoadmapStep] = []
    cumulative_hours = 0.0
    effective_weekly_hours = max(hours_per_week, 1.0)

    for idx, skill in enumerate(ordered_skills, start=1):
        est_hours = hours_map.get(skill, 15)
        # Assign week based on cumulative study hours (1-indexed)
        week_num = int(cumulative_hours // effective_weekly_hours) + 1
        cumulative_hours += est_hours

        prereqs = list(graph.predecessors(skill)) if skill in graph else []
        res = resource_lookup.get(
            skill,
            {
                "resource_title": f"{skill} Official Documentation",
                "resource_url": "https://www.google.com/search?q=" + skill.replace(" ", "+"),
                "resource_type": "Guide",
            },
        )
        is_prereq_only = skill not in target_set
        prio = priority_map.get(
            skill, "Prerequisite" if is_prereq_only else "Important"
        )

        steps.append(
            RoadmapStep(
                order=idx,
                week=week_num,
                skill=skill,
                is_prerequisite_only=is_prereq_only,
                priority=prio,
                estimated_hours=est_hours,
                prerequisites=prereqs,
                resource_title=str(res["resource_title"]),
                resource_url=str(res["resource_url"]),
                resource_type=str(res["resource_type"]),
            )
        )

    return steps


def predict_readiness_date(
    roadmap_steps: List[RoadmapStep],
    priority_df: pd.DataFrame,
    hours_per_day: float,
    target_date: date,
    start_date: date | None = None,
) -> ReadinessPrediction:
    """
    Compute the expected internship-ready date and suggest low-priority skills
    to drop if the target deadline is unrealistic.
    """
    today = start_date or date.today()
    daily_hours = max(float(hours_per_day), 0.5)
    total_hours = sum(step.estimated_hours for step in roadmap_steps)
    days_needed = math.ceil(total_hours / daily_hours) if total_hours > 0 else 0
    predicted_date = today + timedelta(days=days_needed)

    available_days = max((target_date - today).days, 0)
    max_hours_before_target = available_days * daily_hours
    is_realistic = predicted_date <= target_date
    days_over = max((predicted_date - target_date).days, 0)

    suggested_drops: List[str] = []
    hours_saved = 0

    if not is_realistic and total_hours > max_hours_before_target:
        # Build sortable list of droppable low-priority target skills (skip Critical core skills)
        priority_rank = {"Nice-to-have": 0, "Important": 1}
        step_hours = {s.skill: s.estimated_hours for s in roadmap_steps}

        candidates: List[Tuple[int, float, int, str]] = []
        if not priority_df.empty:
            for _, row in priority_df.iterrows():
                skill = str(row["Skill"])
                prio = str(row["Priority"])
                if prio not in priority_rank:
                    continue
                gain = float(row["Individual Score Gain (%)"])
                hrs = step_hours.get(skill, int(row["Est. Hours"]))
                # Prefer dropping Nice-to-have first, then lowest score-gain-per-hour
                candidates.append(
                    (priority_rank[prio], gain / max(hrs, 1), -hrs, skill)
                )
            candidates.sort()

        remaining_hours = total_hours
        for _, _, _, skill in candidates:
            if remaining_hours <= max_hours_before_target:
                break
            hrs = step_hours.get(skill, 0)
            if hrs > 0:
                suggested_drops.append(skill)
                hours_saved += hrs
                remaining_hours -= hrs

    adjusted_hours = max(total_hours - hours_saved, 0)
    adjusted_days = math.ceil(adjusted_hours / daily_hours) if adjusted_hours > 0 else 0
    adjusted_date = today + timedelta(days=adjusted_days)

    return ReadinessPrediction(
        total_hours=total_hours,
        days_needed=days_needed,
        hours_per_day=daily_hours,
        predicted_date=predicted_date,
        target_date=target_date,
        is_realistic=is_realistic,
        days_over_budget=days_over,
        suggested_drops=suggested_drops,
        hours_saved=hours_saved,
        adjusted_date=adjusted_date,
    )
