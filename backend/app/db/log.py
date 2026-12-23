"""SQLite query log, used for failure analysis."""
import json
import sqlite3
from pathlib import Path


def _connect(path: str):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    db.execute("CREATE TABLE IF NOT EXISTS queries (ts TEXT DEFAULT CURRENT_TIMESTAMP, "
               "question TEXT, mode TEXT, support REAL, latency TEXT)")
    return db


def log_query(path: str, question: str, mode: str, support: float, latency: dict):
    db = _connect(path)
    with db:
        db.execute("INSERT INTO queries (question, mode, support, latency) VALUES (?,?,?,?)",
                   (question, mode, support, json.dumps(latency)))
    db.close()


def weak_queries(path: str, below: float = 70) -> list[dict]:
    db = _connect(path)
    rows = db.execute("SELECT ts, question, mode, support FROM queries WHERE support < ? ORDER BY ts DESC LIMIT 50",
                      (below,)).fetchall()
    db.close()
    return [dict(zip(("time", "question", "mode", "support"), r)) for r in rows]
