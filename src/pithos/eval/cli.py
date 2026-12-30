"""``pithos-eval`` command-line interface.

Subcommands:

* ``run`` — load an :class:`EvalConfig` YAML, execute the runner, and
  write per-case JSONL plus an aggregated report.
* ``report`` — re-aggregate an existing run directory (no execution).
* ``list-configs`` — list YAML configs under ``configs/eval/``.
* ``list-suites`` — list predefined suites and task types.
* ``datasets`` — list, install or preview standardized benchmarks.
* ``compare`` — run a suite against registered agents.
* ``analyze`` — alias for ``report``.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from itertools import islice
from pathlib import Path
from typing import Optional, Sequence

import yaml

from .config import SUITES, EvalConfig, is_eval_config
from .datasets import catalog

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _load_price_map(path: Optional[str]) -> dict:
    if not path:
        return {}
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def _find_configs(root: str = "configs/eval") -> list[str]:
    if not os.path.isdir(root):
        return []
    paths = []
    for path in sorted(Path(root).iterdir()):
        if path.suffix not in (".yaml", ".yml") or not path.is_file():
            continue
        try:
            if is_eval_config(yaml.safe_load(path.read_text(encoding="utf-8"))):
                paths.append(str(path))
        except (OSError, yaml.YAMLError) as exc:
            logger.warning("Cannot read %s: %s", path, exc)
    return paths


# ---------------------------------------------------------------------------
# Subcommands
# ---------------------------------------------------------------------------


def _run_config(args: argparse.Namespace) -> EvalConfig:
    if args.command == "compare":
        from pithos import ConfigManager

        if len(set(args.agents)) != len(args.agents) or len(args.agents) < 2:
            raise ValueError("compare requires at least two distinct registered agents")
        manager = ConfigManager()
        subjects = {}
        for agent in args.agents:
            if not manager.get_config(agent, "agents"):
                raise ValueError(f"Unknown registered agent: {agent}")
            subjects[agent] = {"agent": agent}
    elif args.config:
        if args.suite or args.provider or args.base_url:
            raise ValueError("With --config, set suite, provider and base_url in YAML")
        return EvalConfig.from_yaml(args.config)
    else:
        from pithos.agent import canonical_provider

        provider = canonical_provider(args.provider or ("llamacpp" if args.base_url else None))
        if args.base_url and provider != "llamacpp":
            raise ValueError("--base-url requires the llamacpp provider")
        subjects = {args.model: {"model": args.model, "provider": provider}}
        if args.base_url:
            subjects[args.model]["base_url"] = args.base_url
    return EvalConfig.from_dict({
        "name": "compare" if args.command == "compare" else "benchmark",
        "subjects": subjects,
        "suite": args.suite or "smoke",
        "execution": {"rounds": 1},
    })


def cmd_run(args: argparse.Namespace) -> int:
    from .reporter import Reporter
    from .runner import EvalRunner

    config = _run_config(args)
    if not config.subjects or not config.tasks:
        raise ValueError("An evaluation requires at least one subject and one task or suite")
    if args.rounds is not None:
        config.execution.rounds = args.rounds
    if args.seed is not None:
        config.execution.seed = args.seed
    if args.sample_size is not None:
        config.execution.sample_size = args.sample_size
    if args.timeout is not None:
        config.execution.timeout = args.timeout
    config.execution.validate()
    config.offline = config.offline or args.offline
    config.cache_dir = args.cache_dir or config.cache_dir
    config.resume_dir = args.resume
    if args.output_dir:
        config.output.base_dir = args.output_dir

    price_map = _load_price_map(args.price_map)

    runner = EvalRunner(
        config,
        resume=bool(args.resume),
        write_outputs=not args.dry_run,
        max_cases_per_task=args.max_cases,
    )
    runner.analyzer_context.price_map = price_map
    if not args.dry_run:
        print(f"Run directory: {config.run_dir}", flush=True)
    records = runner.run()

    reporter = Reporter(
        config_name=config.name,
        rounds=config.execution.rounds,
        price_map=price_map,
    )
    report = reporter.build_report(records)

    if not args.dry_run:
        paths = reporter.write(report, config.run_dir)
        for path in paths.values():
            print(f"Wrote {path}")

    print(json.dumps(report.class_report, indent=2, default=str))
    if any(r.error for r in records):
        first = next(r for r in records if r.error)
        print(f"Execution errors; first: {first.subject_name}/{first.case_id}: {first.error}",
              file=sys.stderr)
        return 1
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    from .reporter import Reporter, load_records_from_run_dir

    records = load_records_from_run_dir(args.run_dir)
    if not records:
        print(f"No case records found under {args.run_dir}", file=sys.stderr)
        return 1
    manifest_path = Path(args.run_dir) / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    price_map = _load_price_map(args.price_map) if args.price_map else manifest.get("price_map")
    reporter = Reporter(
        config_name=manifest.get("config_name", os.path.basename(args.run_dir)),
        rounds=manifest.get("rounds", max(r.round_num for r in records)),
        price_map=price_map,
    )
    report = reporter.build_report(records)
    paths = reporter.write(report, args.run_dir)
    for path in paths.values():
        print(f"Wrote {path}")
    print(json.dumps(report.class_report, indent=2, default=str))
    return 0


def cmd_list_configs(args: argparse.Namespace) -> int:
    paths = _find_configs(args.dir)
    if not paths:
        print(f"No eval configs found under {args.dir}")
        return 0
    for p in paths:
        print(p)
    return 0


def cmd_list_suites(args: argparse.Namespace) -> int:
    for name, members in SUITES.items():
        print(f"{name:20s}  {', '.join(members)}")
    print("\nTask types:")
    builtin = [
        ("multiple_choice", "Multi-choice accuracy task"),
        ("free_form", "Free-form output with exact/regex/LLM judge"),
        ("tool_use", "Tool-call expectations + ToolTraceGrader"),
        ("memory_recall", "Two-turn memory recall + MemoryRecallGrader"),
        ("self_reflection", "Planted-error correction + RegexMatchGrader"),
    ]
    for name, desc in builtin:
        print(f"{name:20s}  {desc}")
    return 0


def cmd_datasets(args: argparse.Namespace) -> int:
    if args.action == "list":
        for name, spec in catalog.CATALOG.items():
            print(f"{name:16s} {spec.count:6d} test cases  {spec.source}  {spec.license}")
        return 0
    if args.action == "preview" and (args.limit < 1 or len(args.names) != 1):
        raise ValueError("preview requires one dataset and a positive --limit")
    for name in args.names:
        path = catalog.ensure_dataset(name, cache_dir=args.cache_dir, offline=args.offline)
        if args.action == "install":
            print(f"{name}: {path}")
        else:
            with path.open(encoding="utf-8") as fh:
                for line in islice(fh, args.limit):
                    print(line.rstrip())
    return 0


def cmd_analyze(args: argparse.Namespace) -> int:
    # In v1 ``analyze`` is an alias for ``report``; once traces are
    # rehydrated from disk (Phase 6+) this will re-run analyzers.
    return cmd_report(args)


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="pithos-eval", description=__doc__)
    sub = parser.add_subparsers(dest="command")

    datasets = sub.add_parser("datasets", help="Manage benchmark data")
    actions = datasets.add_subparsers(dest="action", required=True)
    actions.add_parser("list")
    for action in ("install", "preview"):
        command = actions.add_parser(action)
        command.add_argument("names", nargs="+", choices=list(catalog.CATALOG))
        command.add_argument("--cache-dir")
        command.add_argument("--offline", action="store_true")
        if action == "preview":
            command.add_argument("--limit", type=int, default=5)
    datasets.set_defaults(func=cmd_datasets)

    run = sub.add_parser("run", help="Run YAML or a model directly")
    source = run.add_mutually_exclusive_group(required=True)
    source.add_argument("--config", help="Path to evaluation YAML")
    source.add_argument("--model", help="Model name, server alias or GGUF path")
    run.add_argument("--provider", help="Model backend: ollama (default), llamacpp or exl")
    run.add_argument("--base-url", help="Running llama.cpp server URL (implies llamacpp)")
    compare = sub.add_parser("compare", help="Compare registered agents")
    compare.add_argument("agents", nargs="+")
    for command in (run, compare):
        command.add_argument("--suite", choices=[*SUITES, *catalog.CATALOG])
        command.add_argument("--rounds", type=int)
        command.add_argument("--output-dir")
        command.add_argument("--price-map")
        command.add_argument("--cache-dir")
        command.add_argument("--offline", action="store_true")
        command.add_argument("--seed", type=int)
        command.add_argument("--timeout", type=float, help="Seconds per subject attempt")
        command.add_argument("--max-cases", type=int, help="Limit cases per task")
        command.add_argument("--sample-size", type=int, help="Seeded sample per task")
        mode = command.add_mutually_exclusive_group()
        mode.add_argument("--resume", metavar="RUN_DIR", help="Resume a matching run")
        mode.add_argument("--no-resume", action="store_true", help="Fresh run (default)")
        command.add_argument("--dry-run", action="store_true", help="Execute without writing results")
        command.set_defaults(func=cmd_run)

    p_report = sub.add_parser("report", help="Re-aggregate an existing run directory")
    p_report.add_argument("--run-dir", required=True)
    p_report.add_argument("--price-map", default=None)
    p_report.set_defaults(func=cmd_report)

    p_list = sub.add_parser("list-configs", help="List eval YAML configs")
    p_list.add_argument("--dir", default="configs/eval")
    p_list.set_defaults(func=cmd_list_configs)

    p_suites = sub.add_parser("list-suites", help="List registered capability suites")
    p_suites.set_defaults(func=cmd_list_suites)

    p_analyze = sub.add_parser("analyze", help="Re-run analyzers on a stored run")
    p_analyze.add_argument("--run-dir", required=True)
    p_analyze.add_argument("--price-map", default=None)
    p_analyze.set_defaults(func=cmd_analyze)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(
        level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s"
    )
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "command", None):
        parser.print_help()
        return 1
    try:
        return args.func(args)
    except (OSError, ValueError, RuntimeError, yaml.YAMLError) as exc:
        print(f"pithos-eval: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
