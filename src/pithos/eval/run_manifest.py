"""Bind resumable evaluation output to the actual inputs, not a calendar date."""

from __future__ import annotations

import hashlib
import json
from dataclasses import fields, is_dataclass
from pathlib import Path
from typing import Any

from .config import EvalConfig
from .models import TaskCase


def _encode(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return {f.name: getattr(value, f.name) for f in fields(value)}
    if isinstance(value, Path):
        return str(value)
    # Programmatically supplied clients/instances are not reusable across processes.
    return f"{type(value).__qualname__}:{id(value)}"


def _digest(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, default=_encode, ensure_ascii=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _registered_inputs(cfg: EvalConfig) -> list[dict]:
    from pithos import ConfigManager

    inputs = []
    for spec in cfg.subjects.values():
        config = spec.config
        if not any(config.get(key) for key in ("agent", "agents", "flowchart")):
            continue
        manager = config.get("config_manager") or ConfigManager()
        agents = config.get("agents", [])
        names = list(agents.values()) if isinstance(agents, dict) else list(agents)
        names.append(config.get("agent"))
        for name in names:
            if isinstance(name, str) and name:
                inputs.append(manager.get_config(name, "agents") or {})
        if config.get("flowchart"):
            inputs.append(manager.get_config(config["flowchart"], "flowcharts") or {})
    return inputs


def prepare_run(
    cfg: EvalConfig,
    subjects: list[str],
    selections: dict[str, list[TaskCase]],
    resume: bool,
    write: bool,
    prices: dict,
) -> None:
    """Validate all inputs before opening any case file for append."""
    if not write and not cfg.resume_dir:
        return
    if not resume and Path(cfg.run_dir).exists():
        cfg.new_run()
    root = Path(cfg.run_dir)
    path = root / "manifest.json"
    signature = _digest([
        cfg.name, cfg.subjects, cfg.tasks, cfg.execution, cfg.analyzers,
        _registered_inputs(cfg), subjects, prices,
        {name: [_digest(c) for c in cases] for name, cases in selections.items()},
    ])
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf-8"))
        if not resume or previous.get("signature") != signature:
            raise ValueError("Cannot resume: configuration or selected cases have changed")
        return
    if cfg.resume_dir or (root / "cases").exists():
        raise ValueError("Cannot resume without a matching run manifest")
    if write:
        root.mkdir(parents=True, exist_ok=True)
        manifest = {
            "signature": signature, "config_name": cfg.name, "subjects": subjects,
            "seed": cfg.execution.seed, "rounds": cfg.execution.rounds,
            "price_map": prices,
            "tasks": {name: len(cases) for name, cases in selections.items()},
        }
        with path.open("x", encoding="utf-8") as fh:
            json.dump(manifest, fh, indent=2)
