"""SQLite persistence layer for MemoryMesh state (memories, edges, decisions, counters)."""

from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path

from engine import Edge, Memory, MemoryMesh

DEFAULT_DB_PATH = os.getenv("MEMORYMESH_DB", str(Path(__file__).resolve().parent / "memorymesh.db"))


class SQLiteMemoryStore:
    """Persists and restores a complete MemoryMesh instance in SQLite."""

    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH) -> None:
        self.db_path = str(db_path)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS memories (
                    id TEXT PRIMARY KEY,
                    subject TEXT NOT NULL,
                    attribute TEXT NOT NULL,
                    value TEXT NOT NULL,
                    source TEXT NOT NULL,
                    context TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    valid_from TEXT NOT NULL,
                    valid_to TEXT,
                    status TEXT NOT NULL,
                    depends_on_json TEXT NOT NULL,
                    provenance_json TEXT NOT NULL,
                    stale_risk INTEGER NOT NULL DEFAULT 0
                );

                CREATE TABLE IF NOT EXISTS edges (
                    id TEXT PRIMARY KEY,
                    source TEXT NOT NULL,
                    target TEXT NOT NULL,
                    type TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS decisions (
                    id TEXT PRIMARY KEY,
                    seq INTEGER NOT NULL,
                    payload_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS mesh_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                """
            )

    def save_mesh(self, mesh: MemoryMesh) -> None:
        """Persist the entire MemoryMesh state inside a single atomic transaction."""
        with self._connect() as conn:
            conn.execute("DELETE FROM memories")
            conn.execute("DELETE FROM edges")
            conn.execute("DELETE FROM decisions")
            conn.execute("DELETE FROM mesh_meta")

            conn.executemany(
                """
                INSERT INTO memories (
                    id, subject, attribute, value, source, context, confidence,
                    valid_from, valid_to, status, depends_on_json, provenance_json, stale_risk
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        m.id,
                        m.subject,
                        m.attribute,
                        m.value,
                        m.source,
                        m.context,
                        m.confidence,
                        m.valid_from,
                        m.valid_to,
                        m.status,
                        json.dumps(m.depends_on),
                        json.dumps(m.provenance),
                        1 if m.stale_risk else 0,
                    )
                    for m in mesh.memories.values()
                ],
            )

            conn.executemany(
                """
                INSERT INTO edges (id, source, target, type, reason, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                [
                    (e.id, e.source, e.target, e.type, e.reason, e.created_at)
                    for e in mesh.edges
                ],
            )

            conn.executemany(
                """
                INSERT INTO decisions (id, seq, payload_json)
                VALUES (?, ?, ?)
                """,
                [
                    (dec["id"], idx, json.dumps(dec))
                    for idx, dec in enumerate(mesh.decisions)
                ],
            )

            conn.executemany(
                "INSERT INTO mesh_meta (key, value) VALUES (?, ?)",
                [
                    ("next_memory_num", str(mesh._next_memory_num)),
                    ("next_edge_num", str(mesh._next_edge_num)),
                    ("next_decision_num", str(mesh._next_decision_num)),
                ],
            )

    def load_mesh(self) -> MemoryMesh:
        """Restore a MemoryMesh instance from SQLite."""
        mesh = MemoryMesh()
        with self._connect() as conn:
            mem_rows = conn.execute("SELECT * FROM memories").fetchall()
            for row in mem_rows:
                mem = Memory(
                    id=row["id"],
                    subject=row["subject"],
                    attribute=row["attribute"],
                    value=row["value"],
                    source=row["source"],
                    context=row["context"],
                    confidence=float(row["confidence"]),
                    valid_from=row["valid_from"],
                    valid_to=row["valid_to"],
                    status=row["status"],
                    depends_on=json.loads(row["depends_on_json"]),
                    provenance=json.loads(row["provenance_json"]),
                    stale_risk=bool(row["stale_risk"]),
                )
                mesh.memories[mem.id] = mem

            edge_rows = conn.execute("SELECT * FROM edges").fetchall()
            for row in edge_rows:
                mesh.edges.append(
                    Edge(
                        id=row["id"],
                        source=row["source"],
                        target=row["target"],
                        type=row["type"],
                        reason=row["reason"],
                        created_at=row["created_at"],
                    )
                )

            dec_rows = conn.execute("SELECT payload_json FROM decisions ORDER BY seq ASC").fetchall()
            mesh.decisions = [json.loads(row["payload_json"]) for row in dec_rows]

            meta_rows = conn.execute("SELECT key, value FROM mesh_meta").fetchall()
            meta = {row["key"]: row["value"] for row in meta_rows}
            mesh._next_memory_num = int(meta.get("next_memory_num", len(mesh.memories) + 1))
            mesh._next_edge_num = int(meta.get("next_edge_num", len(mesh.edges) + 1))
            mesh._next_decision_num = int(meta.get("next_decision_num", len(mesh.decisions) + 1))

        return mesh

    def clear(self) -> MemoryMesh:
        """Delete all persisted state and return a fresh empty MemoryMesh."""
        empty = MemoryMesh()
        self.save_mesh(empty)
        return empty
