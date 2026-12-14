"""Requests and the content-addressed result store.

Every request is hashed (model, messages, temperature, seed, max_tokens, thinking). The answers
are produced on the cluster in batch (fd.batch export -> cluster/run.py -> fd.batch import) and
stored under that key in one SQLite file, runs/<study>/<store>.sqlite. The pipeline reads them
from there; missing answers are reported, not requested.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from dataclasses import dataclass, field

from fd.paths import RUNS


@dataclass
class Request:
    model: str
    messages: list[dict]
    temperature: float
    seed: int
    max_tokens: int
    thinking: bool = False
    meta: dict = field(default_factory=dict)   # not sent to the model; used by the parsers

    @property
    def key(self) -> str:
        payload = json.dumps([self.model, self.messages, self.temperature, self.seed, self.max_tokens, self.thinking],
                             ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(payload.encode()).hexdigest()

    def batch_line(self) -> dict:
        """What the cluster runner needs for this call (no meta: nothing beyond the prompt leaves)."""
        return {"key": self.key, "model": self.model, "messages": self.messages, "temperature": self.temperature,
                "seed": self.seed, "max_tokens": self.max_tokens, "thinking": self.thinking}


COLUMNS = ["key", "model", "seed", "thinking", "text", "reasoning", "prompt_tokens", "completion_tokens",
           "finish_reason", "latency_s", "backend", "info"]


class Store:
    """One SQLite file with one row per answered call. Thread-safe for the run's thread pool."""

    def __init__(self, study: str, name: str = "results"):
        self.path = RUNS / study / f"{name}.sqlite"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.db = sqlite3.connect(self.path, check_same_thread=False)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("""CREATE TABLE IF NOT EXISTS results (
            key TEXT PRIMARY KEY, model TEXT, seed INTEGER, thinking INTEGER, text TEXT, reasoning TEXT,
            prompt_tokens INTEGER, completion_tokens INTEGER, finish_reason TEXT, latency_s REAL,
            backend TEXT, info TEXT)""")
        self.pending = 0

    def get(self, key: str) -> dict | None:
        with self.lock:
            row = self.db.execute(f"SELECT {', '.join(COLUMNS)} FROM results WHERE key = ?", (key,)).fetchone()
        return dict(zip(COLUMNS, row)) if row else None

    def has(self, keys: list[str]) -> set[str]:
        found = set()
        with self.lock:
            for i in range(0, len(keys), 900):
                chunk = keys[i:i + 900]
                q = f"SELECT key FROM results WHERE key IN ({','.join('?' * len(chunk))})"
                found |= {r[0] for r in self.db.execute(q, chunk)}
        return found

    def put(self, rec: dict, replace: bool = False) -> bool:
        """Insert one answer. Returns False if the key was already there (and replace is False)."""
        vals = [rec.get(c) for c in COLUMNS]
        vals[COLUMNS.index("thinking")] = int(bool(rec.get("thinking")))
        if isinstance(rec.get("info"), dict):
            vals[COLUMNS.index("info")] = json.dumps(rec["info"], ensure_ascii=False)
        verb = "INSERT OR REPLACE" if replace else "INSERT OR IGNORE"
        with self.lock:
            cur = self.db.execute(f"{verb} INTO results ({', '.join(COLUMNS)}) VALUES ({','.join('?' * len(COLUMNS))})", vals)
            self.pending += 1
            if self.pending >= 2000:
                self.db.commit()
                self.pending = 0
        return cur.rowcount > 0

    def commit(self) -> None:
        with self.lock:
            self.db.commit()
            self.pending = 0


class MissingResult(Exception):
    pass


class CachedClient:
    """Answers from the result store only."""

    def __init__(self, study: str, store: str = "results"):
        self.store = Store(study, store)

    def complete(self, req: Request) -> dict:
        rec = self.store.get(req.key)
        if rec is None:
            raise MissingResult(req.key)
        return rec | {"cache_hit": True}

    def close(self) -> None:
        self.store.commit()


def make_client(design: dict) -> CachedClient:
    return CachedClient(design["study"], design.get("store", "results"))
