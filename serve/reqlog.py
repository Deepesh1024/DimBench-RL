"""Request log: one row per served request, to Postgres (e.g. Neon) if DATABASE_URL is set, else SQLite.

Rows are buffered and written between load levels, so database round trips never land inside
a timed window. Images are not stored: (split, idx) regenerates any drawing exactly, and
image_sha256 proves it is the same one.
"""
import os
import sqlite3
from urllib.parse import urlparse

COLS = ["ts", "run_id", "mode", "concurrency", "split", "idx", "kind", "image_sha256", "question",
        "output", "parsed", "answer", "correct", "latency_ms", "ttft_ms", "prompt_tokens",
        "completion_tokens", "model", "error"]

_TYPES = dict(ts="TIMESTAMPTZ", concurrency="INT", idx="INT", parsed="DOUBLE PRECISION",
              answer="DOUBLE PRECISION", correct="BOOLEAN", latency_ms="DOUBLE PRECISION",
              ttft_ms="DOUBLE PRECISION", prompt_tokens="INT", completion_tokens="INT")


class RequestLog:
    def __init__(self, sqlite_path):
        url = os.environ.get("DATABASE_URL", "")
        self.rows = []
        if url.startswith(("postgres://", "postgresql://")):
            import psycopg
            self.pg, self.conn = True, psycopg.connect(url, autocommit=True)
            self.where = f"postgres at {urlparse(url).hostname}"
            cols = ", ".join(f"{k} {_TYPES.get(k, 'TEXT')}" for k in COLS)
            self.conn.execute(f"CREATE TABLE IF NOT EXISTS requests (id BIGSERIAL PRIMARY KEY, {cols})")
            ph = "%s"
        else:
            os.makedirs(os.path.dirname(sqlite_path) or ".", exist_ok=True)
            self.pg, self.conn = False, sqlite3.connect(sqlite_path)
            self.where = f"sqlite at {sqlite_path}"
            self.conn.execute(f"CREATE TABLE IF NOT EXISTS requests (id INTEGER PRIMARY KEY, {', '.join(COLS)})")
            ph = "?"
        for col in ("run_id", "ts"):
            self.conn.execute(f"CREATE INDEX IF NOT EXISTS requests_{col} ON requests ({col})")
        self.sql = f"INSERT INTO requests ({', '.join(COLS)}) VALUES ({', '.join([ph] * len(COLS))})"

    def add(self, row):
        self.rows.append(tuple(row.get(k) for k in COLS))

    def flush(self):
        if not self.rows:
            return
        if self.pg:
            with self.conn.cursor() as cur:
                cur.executemany(self.sql, self.rows)
        else:
            self.conn.executemany(self.sql, self.rows)
            self.conn.commit()
        self.rows = []

    def close(self):
        self.flush()
        self.conn.close()
