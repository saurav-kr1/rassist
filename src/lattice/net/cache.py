import hashlib
import json
import sqlite3
import time
from functools import lru_cache
from pathlib import Path

from lattice.config import get_settings

def make_key(
    base_url: str,
    path: str,
    params: dict | None
) -> str:

    canonical = json.dumps(
        {
            "url": base_url + path,
            "params": params or {}
        },
        sort_keys=True
    )

    return hashlib.sha256(
        canonical.encode()
    ).hexdigest()

class ResponseCache:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        self._db = sqlite3.connect(path)

        self._db.execute(
            "CREATE TABLE IF NOT EXISTS http_cache ("
            "key TEXT PRIMARY KEY, "
            "body TEXT NOT NULL, "
            "created REAL NOT NULL)"
        )

        self._db.commit()

    def get(
        self,
        key: str,
        max_age_seconds: float
    ) -> dict | None:

        row = self._db.execute(
            "SELECT body, created "
            "FROM http_cache WHERE key = ?",
            (key,)
        ).fetchone()

        if row is None:
            return None

        body, created = row

        if time.time() - created > max_age_seconds:
            return None

        return json.loads(body)

    def set(self, key: str, data: dict) -> None:
        self._db.execute(
            "INSERT OR REPLACE INTO http_cache "
            "(key, body, created) VALUES (?, ?, ?)",
            (key, json.dumps(data), time.time())
        )

        self._db.commit()

    def clear(self) -> int:
        """Delete every cached response and return how many were removed."""
        cursor = self._db.execute("DELETE FROM http_cache")
        self._db.commit()
        return cursor.rowcount

    def close(self) -> None:
        self._db.close()

@lru_cache
def get_cache() -> ResponseCache:
    return ResponseCache(
        get_settings().cache_path
    )
