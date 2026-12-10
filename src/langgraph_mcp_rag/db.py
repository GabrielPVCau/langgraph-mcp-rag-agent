"""SQLite seed and strictly parameterized query helpers for project & commission data."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

DEFAULT_DB_PATH = Path("obras.db")

SEED_REPS: list[tuple[str, str, str, str]] = [
    ("v1", "Carlos Mendes", "Sudeste", "sales_rep"),
    ("v2", "Mariana Silva", "Sul", "sales_rep"),
    ("mgr1", "Roberto Almeida", "Nacional", "manager"),
]

SEED_PROJECTS: list[tuple[str, str, str, str, str, float, float]] = [
    (
        "PRJ-101",
        "v1",
        "Construtora Horizonte",
        "Residencial Horizonte",
        "Em Andamento",
        450000.0,
        0.05,
    ),
    ("PRJ-102", "v1", "Grupo Norte", "Torre Comercial Norte", "Concluído", 820000.0, 0.06),
    (
        "PRJ-201",
        "v2",
        "Logística Sul S.A.",
        "Parque Logístico Sul",
        "Em Andamento",
        1200000.0,
        0.07,
    ),
    (
        "PRJ-202",
        "v2",
        "Atlântico Empreendimentos",
        "Centro Empresarial Atlântico",
        "Proposta",
        600000.0,
        0.055,
    ),
]


def get_connection(db_path: str | Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    """Open a SQLite connection with row_factory configured for dict-like access."""
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_database(db_path: str | Path = DEFAULT_DB_PATH, *, reset: bool = False) -> Path:
    """Create schema and idempotently seed sales reps and projects."""
    resolved = Path(db_path)
    resolved.parent.mkdir(parents=True, exist_ok=True)

    with get_connection(resolved) as conn:
        if reset:
            conn.execute("DROP TABLE IF EXISTS projects;")
            conn.execute("DROP TABLE IF EXISTS sales_reps;")

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS sales_reps (
                rep_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                region TEXT NOT NULL,
                role TEXT NOT NULL
            );
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS projects (
                project_id TEXT PRIMARY KEY,
                rep_id TEXT NOT NULL,
                client_name TEXT NOT NULL,
                title TEXT NOT NULL,
                status TEXT NOT NULL,
                contract_value REAL NOT NULL,
                commission_rate REAL NOT NULL,
                FOREIGN KEY (rep_id) REFERENCES sales_reps(rep_id)
            );
            """
        )

        conn.executemany(
            """
            INSERT OR IGNORE INTO sales_reps (rep_id, name, region, role)
            VALUES (?, ?, ?, ?);
            """,
            SEED_REPS,
        )
        conn.executemany(
            """
            INSERT OR IGNORE INTO projects (
                project_id, rep_id, client_name, title, status, contract_value, commission_rate
            )
            VALUES (?, ?, ?, ?, ?, ?, ?);
            """,
            SEED_PROJECTS,
        )
        conn.commit()

    return resolved


def query_rep_profile(db_path: str | Path, rep_id: str) -> dict[str, Any] | None:
    """Fetch a single sales representative profile using a parameterized query."""
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT rep_id, name, region, role FROM sales_reps WHERE rep_id = ?;",
            (rep_id,),
        ).fetchone()
        return dict(row) if row is not None else None


def query_projects_by_rep(db_path: str | Path, rep_id: str) -> list[dict[str, Any]]:
    """Fetch projects and computed commissions for a rep using parameterized SQL."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT
                p.project_id,
                p.rep_id,
                r.name AS rep_name,
                p.client_name,
                p.title,
                p.status,
                p.contract_value,
                p.commission_rate
            FROM projects p
            JOIN sales_reps r ON p.rep_id = r.rep_id
            WHERE p.rep_id = ?
            ORDER BY p.project_id ASC;
            """,
            (rep_id,),
        ).fetchall()

    results: list[dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        item["commission_amount"] = round(
            float(item["contract_value"]) * float(item["commission_rate"]), 2
        )
        results.append(item)
    return results
