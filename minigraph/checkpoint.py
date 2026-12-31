"""Save state after each step as JSON in SQLite."""
from __future__ import annotations

import json
import sqlite3
import types
from contextlib import closing
from dataclasses import asdict, dataclass, fields, is_dataclass
from typing import Any, Union, get_args, get_origin, get_type_hints


def decode(hint: Any, value: Any) -> Any:
    """Rebuild typed objects from JSON data, guided by the type hints."""
    if value is None:
        return None
    if is_dataclass(hint):
        hints = get_type_hints(hint)
        return hint(**{f.name: decode(hints[f.name], value[f.name])
                       for f in fields(hint) if f.init and f.name in value})
    origin, args = get_origin(hint), get_args(hint)
    if origin is list and args:
        return [decode(args[0], v) for v in value]
    if origin in (Union, types.UnionType):
        options = [a for a in args if a is not type(None)]
        return decode(options[0], value) if len(options) == 1 else value
    return value


@dataclass
class Checkpoint:
    step: int
    next_node: str
    data: dict


class SQLiteSaver:
    def __init__(self, path: str):
        self.path = path
        self._execute(
            "CREATE TABLE IF NOT EXISTS checkpoints ("
            "run_id TEXT, step INTEGER, next_node TEXT, state TEXT, "
            "PRIMARY KEY (run_id, step))")

    def _execute(self, sql: str, params: tuple = ()) -> list:
        with closing(sqlite3.connect(self.path)) as db, db:  # commit, then close
            return db.execute(sql, params).fetchall()

    def save(self, run_id: str, step: int, next_node: str, state: Any) -> None:
        self._execute("INSERT INTO checkpoints VALUES (?, ?, ?, ?)",
                      (run_id, step, next_node, json.dumps(asdict(state))))

    def latest(self, run_id: str) -> Checkpoint | None:
        rows = self._execute(
            "SELECT step, next_node, state FROM checkpoints "
            "WHERE run_id = ? ORDER BY step DESC LIMIT 1", (run_id,))
        if not rows:
            return None
        step, next_node, state = rows[0]
        return Checkpoint(step, next_node, json.loads(state))
