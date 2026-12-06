"""
SQLite database utilities for SkillMatch AI.

Stores each resume analysis (timestamp, resume name, target role, match score,
credibility score, semantic score, and TF-IDF score) so users can track
their improvement over time in the Progress tab.
"""

from __future__ import annotations

import os
import sqlite3
from contextlib import closing
from datetime import datetime
from typing import Optional

import pandas as pd

# Default path to the SQLite database file inside db/
DEFAULT_DB_PATH = os.path.join(os.path.dirname(__file__), "skillmatch.db")


def get_connection(db_path: str = DEFAULT_DB_PATH) -> sqlite3.Connection:
    """Create and return a SQLite connection, ensuring the parent folder exists."""
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    return sqlite3.connect(db_path)


def init_db(db_path: str = DEFAULT_DB_PATH) -> None:
    """Create the analysis_history table if it does not already exist."""
    with closing(get_connection(db_path)) as conn:
        with conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS analysis_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    analyzed_at TEXT NOT NULL,
                    resume_name TEXT NOT NULL,
                    role TEXT NOT NULL,
                    match_score REAL NOT NULL,
                    credibility_score REAL NOT NULL,
                    tfidf_score REAL NOT NULL,
                    semantic_score REAL NOT NULL,
                    matched_count INTEGER NOT NULL,
                    missing_count INTEGER NOT NULL
                )
                """
            )


def save_analysis(
    resume_name: str,
    role: str,
    match_score: float,
    credibility_score: float,
    tfidf_score: float,
    semantic_score: float,
    matched_count: int,
    missing_count: int,
    analyzed_at: Optional[str] = None,
    db_path: str = DEFAULT_DB_PATH,
) -> int:
    """
    Insert one resume-to-role analysis record into SQLite.

    Returns the newly inserted row ID.
    """
    init_db(db_path)
    timestamp = analyzed_at or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with closing(get_connection(db_path)) as conn:
        with conn:
            cursor = conn.execute(
                """
                INSERT INTO analysis_history (
                    analyzed_at,
                    resume_name,
                    role,
                    match_score,
                    credibility_score,
                    tfidf_score,
                    semantic_score,
                    matched_count,
                    missing_count
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    timestamp,
                    resume_name,
                    role,
                    round(float(match_score), 2),
                    round(float(credibility_score), 2),
                    round(float(tfidf_score), 2),
                    round(float(semantic_score), 2),
                    int(matched_count),
                    int(missing_count),
                ),
            )
            return int(cursor.lastrowid)


def load_history(
    role: Optional[str] = None, db_path: str = DEFAULT_DB_PATH
) -> pd.DataFrame:
    """
    Fetch saved analysis records ordered chronologically (oldest -> newest).

    If `role` is provided, filter records to that role only.
    """
    init_db(db_path)
    with closing(get_connection(db_path)) as conn:
        if role and role != "All Roles":
            df = pd.read_sql_query(
                """
                SELECT * FROM analysis_history
                WHERE role = ?
                ORDER BY analyzed_at ASC, id ASC
                """,
                conn,
                params=(role,),
            )
        else:
            df = pd.read_sql_query(
                """
                SELECT * FROM analysis_history
                ORDER BY analyzed_at ASC, id ASC
                """,
                conn,
            )
    return df


def clear_history(db_path: str = DEFAULT_DB_PATH) -> None:
    """Delete all saved records from analysis_history."""
    init_db(db_path)
    with closing(get_connection(db_path)) as conn:
        with conn:
            conn.execute("DELETE FROM analysis_history")
