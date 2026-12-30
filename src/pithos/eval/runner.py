"""Evaluation runner — orchestrates subject runs across cases and rounds.

The runner is the heart of ``pithos.eval``. It:

1. Builds (or accepts) the per-config subjects, tasks, and analyzers.
2. Iterates over the configured rounds and the cartesian product of
   subjects × tasks × cases.
3. For each iteration: executes the subject, runs the analyzer pipeline
   on the resulting trace, grades the output, and emits a
   :class:`~pithos.eval.models.CaseRecord`.
4. Persists each case as a single JSONL line under
   ``{run_dir}/cases/round_{n}/{subject}__{task}.jsonl`` so runs are
   resumable and reports can be regenerated offline.

The runner does **not** perform aggregation; that is the
:class:`~pithos.eval.reporter.Reporter`'s job.
"""

from __future__ import annotations

import logging
import os
import time
import traceback
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import replace
from threading import Thread
from typing import Any, Iterable, Optional
from urllib.parse import quote

from .config import EvalConfig
from .models import (
    CaseRecord,
    EvalTrace,
    GradeResult,
    RunContext,
    SubjectRun,
    TaskCase,
    TrajectoryIssue,
)
from .run_manifest import prepare_run
from .selection import select_cases
from .serde import dump_record, load_records, restore_trace

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _case_file(run_dir: str, round_num: int, subject: str, task: str) -> str:
    filename = f"{quote(subject, safe='')}__{quote(task, safe='')}.jsonl"
    return os.path.join(
        run_dir, "cases", f"round_{round_num}", filename
    )


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


class EvalRunner:
    """Coordinates subjects, tasks, and analyzers across rounds."""

    def __init__(
        self,
        config: EvalConfig,
        *,
        subjects: Optional[dict[str, Any]] = None,
        tasks: Optional[dict[str, Any]] = None,
        analyzers: Optional[list[Any]] = None,
        analyzer_context: Optional[Any] = None,
        tool_registry: Optional[Any] = None,
        resume: bool = True,
        write_outputs: bool = True,
        max_cases_per_task: Optional[int] = None,
    ) -> None:
        self.config = config
        self.tool_registry = tool_registry
        self.resume = resume
        self.write_outputs = write_outputs
        self.max_cases_per_task = max_cases_per_task
        self._unfinished: dict[str, Future[SubjectRun]] = {}

        self.subjects = subjects or self._build_subjects()
        self.tasks = tasks or self._build_tasks()
        self.analyzers = analyzers if analyzers is not None else self._build_analyzers()
        self.analyzer_context = analyzer_context or self._build_analyzer_context()

    # ------------------------------------------------------------------
    # Construction helpers (lazy imports keep optional deps optional)
    # ------------------------------------------------------------------

    def _build_subjects(self) -> dict[str, Any]:
        from .subjects.base import build_subject

        return {
            name: build_subject(spec) for name, spec in self.config.subjects.items()
        }

    def _build_tasks(self) -> dict[str, Any]:
        from .tasks.base import build_task

        tasks = {}
        for name, spec in self.config.tasks.items():
            if "catalog" in spec.dataset:
                from .datasets.catalog import ensure_dataset

                path = ensure_dataset(
                    spec.dataset["catalog"],
                    cache_dir=self.config.cache_dir,
                    offline=self.config.offline,
                )
                spec = replace(spec, dataset={**spec.dataset, "path": str(path)})
            if spec.dataset.get("type") == "multiple_choice":
                spec = replace(spec, dataset={"seed": self.config.execution.seed, **spec.dataset})
            tasks[name] = build_task(spec)
        return tasks

    def _build_analyzers(self) -> list[Any]:
        from .trace.analyzers import build_analyzer

        return [build_analyzer(spec) for spec in self.config.analyzers]

    def _build_analyzer_context(self) -> Any:
        from .trace.analyzers import AnalyzerContext

        return AnalyzerContext(tool_registry=self.tool_registry)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def selected_cases(self) -> dict[str, list[TaskCase]]:
        execution = self.config.execution
        execution.validate()
        if not self.subjects or not self.tasks:
            raise ValueError("An evaluation requires at least one subject and one task")
        if self.max_cases_per_task is not None and self.max_cases_per_task < 1:
            raise ValueError("max_cases must be positive")
        name = self.config.name
        if not name or any(c in name for c in "/\\:") or name in (".", ".."):
            raise ValueError(f"Invalid evaluation name: {name!r}")
        filenames = {
            _case_file("", 1, subject, task).casefold()
            for subject in self.subjects for task in self.tasks
        }
        if len(filenames) != len(self.subjects) * len(self.tasks):
            raise ValueError("Subject and task names produce conflicting output paths")
        return {
            name: select_cases(
                task.cases(), seed=execution.seed, sample_size=execution.sample_size,
                limit=self.max_cases_per_task,
            )
            for name, task in self.tasks.items()
        }

    def run(
        self, *, selections: Optional[dict[str, list[TaskCase]]] = None
    ) -> list[CaseRecord]:
        """Execute the configured matrix and return all case records."""
        all_records: list[CaseRecord] = []
        if selections is None:
            selections = self.selected_cases()
        rounds = self.config.execution.rounds
        prepare_run(
            self.config, list(self.subjects), selections, self.resume,
            self.write_outputs, self.analyzer_context.price_map,
        )

        for round_num in range(1, rounds + 1):
            for task_name, task in self.tasks.items():
                cases = selections[task_name]
                round_records = self._run_round(round_num, task_name, task, cases)
                all_records.extend(round_records)

        return all_records

    # ------------------------------------------------------------------
    # Per-round execution (parallel across subjects)
    # ------------------------------------------------------------------

    def _run_round(
        self,
        round_num: int,
        task_name: str,
        task: Any,
        cases: list[TaskCase],
    ) -> list[CaseRecord]:
        parallelism = max(1, int(self.config.execution.parallelism))
        records: list[CaseRecord] = []

        if parallelism == 1 or len(self.subjects) == 1:
            for subject_name, subject in self.subjects.items():
                records.extend(
                    self._run_subject_round(
                        round_num, subject_name, subject, task_name, task, cases
                    )
                )
            return records

        with ThreadPoolExecutor(max_workers=parallelism) as pool:
            futures = {
                pool.submit(
                    self._run_subject_round,
                    round_num,
                    subject_name,
                    subject,
                    task_name,
                    task,
                    cases,
                ): subject_name
                for subject_name, subject in self.subjects.items()
            }
            for fut in as_completed(futures):
                records.extend(fut.result())
        return records

    # ------------------------------------------------------------------
    # Per-(subject, round) execution
    # ------------------------------------------------------------------

    def _run_subject_round(
        self,
        round_num: int,
        subject_name: str,
        subject: Any,
        task_name: str,
        task: Any,
        cases: Iterable[TaskCase],
    ) -> list[CaseRecord]:
        records: list[CaseRecord] = []
        out_file = _case_file(self.config.run_dir, round_num, subject_name, task_name)
        completed: dict[str, CaseRecord] = {}
        if self.resume and (self.write_outputs or self.config.resume_dir):
            for prior in load_records(out_file):
                cid = prior["case_id"]
                if cid in completed:
                    raise ValueError(f"Duplicate case {cid!r} in {out_file}")
                completed[cid] = self._record_from_dict(prior)

        if self.write_outputs:
            _ensure_dir(os.path.dirname(out_file))

        for index, case in enumerate(cases):
            if case.case_id in completed:
                records.append(completed[case.case_id])
                continue
            record = self._evaluate_case(
                round_num, subject_name, subject, task_name, task, case, index
            )
            records.append(record)
            if self.write_outputs:
                saved = replace(
                    record,
                    trace=record.trace if self.config.output.save_traces else None,
                    metrics_snapshot=record.metrics_snapshot if self.config.output.save_metrics else {},
                )
                if saved.trace and not self.config.output.save_metrics:
                    saved.trace = replace(saved.trace, metrics_snapshot={})
                with open(out_file, "a", encoding="utf-8") as fh:
                    fh.write(dump_record(saved) + "\n")
        return records

    # ------------------------------------------------------------------
    # Single case evaluation (with retry on subject error)
    # ------------------------------------------------------------------

    def _attempt(
        self, name: str, subject: Any, case: TaskCase, ctx: RunContext
    ) -> SubjectRun:
        # A blocked backend cannot safely be killed or reused by a retry.
        pending = self._unfinished.get(name)
        if pending is not None and not pending.done():
            raise TimeoutError("Previous timeout: subject is still running")
        result: Future[SubjectRun] = Future()

        def invoke() -> None:
            try:
                result.set_result(subject.run(case, ctx))
            except BaseException as exc:
                result.set_exception(exc)

        timeout = self.config.execution.timeout
        Thread(target=invoke, daemon=True, name=f"eval-{name}").start()
        try:
            return result.result(timeout=timeout)
        except TimeoutError as exc:
            self._unfinished[name] = result
            raise TimeoutError(f"Subject timeout after {timeout:g}s") from exc

    def _evaluate_case(
        self,
        round_num: int,
        subject_name: str,
        subject: Any,
        task_name: str,
        task: Any,
        case: TaskCase,
        case_index: int,
    ) -> CaseRecord:
        started = time.monotonic()
        metadata = dict(case.metadata)
        spec = self.config.tasks.get(task_name)
        metadata.setdefault("dataset", (spec.dataset.get("builtin") if spec else None) or task_name)
        retries = max(0, int(self.config.execution.num_retries))
        last_error: Optional[str] = None
        run: Optional[SubjectRun] = None
        for attempt in range(retries + 1):
            ctx = RunContext(
                round_num=round_num,
                case_index=case_index,
                tool_registry=self.tool_registry,
                extras={
                    "timeout": self.config.execution.timeout,
                    "isolate_cases": self.config.execution.isolate_cases,
                },
            )
            try:
                run = self._attempt(subject_name, subject, case, ctx)
                if run.error is None:
                    last_error = None
                    break
                last_error = run.error
            except TimeoutError as exc:
                last_error = f"TimeoutError: {exc}"
                run = None
                break
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                logger.warning(
                    "Subject %s case %s attempt %d failed: %s",
                    subject_name,
                    case.case_id,
                    attempt + 1,
                    last_error,
                )
                run = None

        if run is None or last_error is not None:
            return CaseRecord(
                subject_name=subject_name,
                case_id=case.case_id,
                round_num=round_num,
                task_name=task_name,
                task_type=case.task_type,
                output=run.output if run else "",
                grade=GradeResult(grader="error", score=0.0, passed=False),
                error=last_error or "subject raised",
                metadata=metadata,
                trace=run.trace if run else None,
                latency_ms=(time.monotonic() - started) * 1000,
            )

        # Trajectory analyzers.
        trace: Optional[EvalTrace] = run.trace
        issues: list[TrajectoryIssue] = []
        if trace is not None:
            for analyzer in self.analyzers:
                try:
                    issues.extend(analyzer.analyze(trace, self.analyzer_context))
                except Exception as exc:
                    logger.warning(
                        "Analyzer %s failed on %s/%s: %s",
                        getattr(analyzer, "analyzer_name", type(analyzer).__name__),
                        subject_name,
                        case.case_id,
                        exc,
                    )

        # Grade.
        ctx.extras["trace"] = trace
        ctx.extras["subject_run"] = run
        try:
            grade = task.grade(case, run.output, ctx)
            if grade.detail.get("error"):
                last_error = f"Grader error: {grade.detail['error']}"
        except Exception as exc:
            last_error = f"Grader error: {exc}"
            logger.warning(
                "Grader for task %s raised on %s/%s: %s",
                task_name,
                subject_name,
                case.case_id,
                exc,
            )
            grade = GradeResult(
                grader="error",
                score=0.0,
                passed=False,
                detail={
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                },
            )

        snapshot: dict[str, Any] = {}
        if run.metrics is not None and hasattr(run.metrics, "get_snapshot"):
            try:
                snapshot = run.metrics.get_snapshot()
            except Exception:  # pragma: no cover - defensive
                snapshot = {}

        return CaseRecord(
            subject_name=subject_name,
            case_id=case.case_id,
            round_num=round_num,
            task_name=task_name,
            task_type=case.task_type,
            output=run.output,
            grade=grade,
            issues=issues,
            trace=trace,
            metrics_snapshot=snapshot,
            error=last_error,
            metadata=metadata,
            latency_ms=(
                trace.end_to_end_ms if trace and trace.end_to_end_ms
                else (time.monotonic() - started) * 1000
            ),
        )

    # ------------------------------------------------------------------
    # JSONL → CaseRecord rehydration
    # ------------------------------------------------------------------

    @staticmethod
    def _record_from_dict(data: dict) -> CaseRecord:
        grade_data = data.get("grade") or {}
        grade = GradeResult(
            grader=grade_data.get("grader", "unknown"),
            score=float(grade_data.get("score", 0.0)),
            passed=grade_data.get("passed"),
            detail=dict(grade_data.get("detail") or {}),
        )
        issues = []
        from .models import TrajectoryIssue, TrajectoryIssueSeverity

        for raw in data.get("issues") or []:
            sev_raw = raw.get("severity", "warning")
            try:
                severity = TrajectoryIssueSeverity(sev_raw)
            except ValueError:
                severity = TrajectoryIssueSeverity.WARNING
            issues.append(
                TrajectoryIssue(
                    analyzer=raw.get("analyzer", "unknown"),
                    code=raw.get("code", "issue"),
                    message=raw.get("message", ""),
                    severity=severity,
                    step=raw.get("step"),
                    detail=dict(raw.get("detail") or {}),
                )
            )
        return CaseRecord(
            subject_name=data.get("subject_name", ""),
            case_id=data.get("case_id", ""),
            round_num=int(data.get("round_num", 1)),
            task_name=data.get("task_name", ""),
            task_type=data.get("task_type", ""),
            output=data.get("output", ""),
            grade=grade,
            issues=issues,
            trace=restore_trace(data.get("trace")),
            latency_ms=data.get("latency_ms"),
            metrics_snapshot=dict(data.get("metrics_snapshot") or {}),
            error=data.get("error"),
            metadata=dict(data.get("metadata") or {}),
        )
