"""JSON serialisation helpers for eval dataclasses.

The runner persists :class:`~pithos.eval.models.CaseRecord` objects as
JSONL so runs are resumable and reports can be regenerated offline.
``MetricsCollector`` instances are *not* serialised — analyzers and the
reporter consume ``metrics_snapshot`` instead.
"""

from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from datetime import datetime
from enum import Enum
from typing import Any, Optional

from .models import EvalTrace, TraceNode


def restore_trace(data: Optional[dict]) -> Optional[EvalTrace]:
    if not data:
        return None

    def with_dates(item: dict) -> dict:
        result = dict(item)
        for key in ("started_at", "ended_at"):
            if result.get(key):
                result[key] = datetime.fromisoformat(result[key])
        return result

    trace = with_dates(data)
    trace["nodes"] = [TraceNode(**with_dates(node)) for node in data.get("nodes", [])]
    return EvalTrace(**trace)


def _default(o: Any) -> Any:
    if isinstance(o, datetime):
        return o.isoformat()
    if isinstance(o, Enum):
        return o.value
    if is_dataclass(o) and not isinstance(o, type):
        return asdict(o)
    raise TypeError(f"Object of type {type(o).__name__} is not JSON serialisable")


def record_to_dict(record: Any) -> dict[str, Any]:
    """Convert a dataclass (e.g. CaseRecord) to a JSON-safe dict."""
    if is_dataclass(record) and not isinstance(record, type):
        record = asdict(record)
    return json.loads(json.dumps(record, default=_default))


def dump_record(record: Any) -> str:
    """Serialise a record to a single-line JSON string."""
    return json.dumps(record, default=_default, ensure_ascii=False)


def load_records(path: str) -> list[dict[str, Any]]:
    """Read a JSONL file and return decoded dicts (one per line).

    Missing files return an empty list so callers can use the result
    directly for resume logic.
    """
    import os

    if not os.path.exists(path):
        return []
    out: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for number, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid case record at {path}:{number}: {exc}") from exc
    return out
