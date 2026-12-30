"""Eval report aggregation.

Reads a list of :class:`~pithos.eval.models.CaseRecord` (either fresh
from a runner or rehydrated from JSONL) and produces an
:class:`~pithos.eval.models.EvalReport` containing per-subject summary
statistics plus the C.L.A.S.S. row dump from
:func:`pithos.eval.metrics_view.build_class_report`.

Bootstrap CI math is reproduced from the legacy benchmark
``eval_utils.calculate_llm_stats`` using only stdlib so pandas / numpy
remain optional.
"""

from __future__ import annotations

import csv
import json
import logging
import os
import random
from collections import defaultdict
from math import ceil
from statistics import mean as _mean, median, pstdev as _pstdev
from typing import Any, Iterable, Optional

from .metrics_view import build_class_report
from .models import CaseRecord, EvalReport
from .serde import _default, load_records

logger = logging.getLogger(__name__)


def _bootstrap_ci(
    scores: list[float], n: int = 1000, alpha: float = 0.05
) -> tuple[float, float]:
    """Return a percentile bootstrap CI for the mean of *scores*.

    Uses the stdlib ``random`` module so we do not require numpy. ``n``
    defaults to 1000 (vs. legacy 10000) which is adequate for CI display
    and keeps the test suite fast; callers that want tighter intervals
    can pass a higher *n*.
    """
    if not scores:
        return (0.0, 0.0)
    if len(scores) == 1:
        return (float(scores[0]), float(scores[0]))
    rng = random.Random(1234)
    k = len(scores)
    means: list[float] = []
    for _ in range(n):
        sample = [scores[rng.randrange(k)] for _ in range(k)]
        means.append(sum(sample) / k)
    means.sort()
    lo_idx = max(0, int(n * (alpha / 2)) - 1)
    hi_idx = min(n - 1, int(n * (1 - alpha / 2)))
    return (means[lo_idx], means[hi_idx])


class Reporter:
    """Build and persist :class:`EvalReport` instances."""

    def __init__(
        self,
        config_name: str = "eval",
        rounds: int = 1,
        *,
        price_map: Optional[dict[str, dict[str, float]]] = None,
        bootstrap_n: int = 1000,
    ) -> None:
        self.config_name = config_name
        self.rounds = rounds
        self.price_map = price_map or {}
        self.bootstrap_n = bootstrap_n

    # ------------------------------------------------------------------
    # Aggregation
    # ------------------------------------------------------------------

    def build_report(self, records: Iterable[CaseRecord]) -> EvalReport:
        records = list(records)
        report = EvalReport(
            config_name=self.config_name,
            rounds=self.rounds,
            case_records=records,
        )
        grouped: dict[str, list[CaseRecord]] = defaultdict(list)
        for record in records:
            grouped[record.subject_name].append(record)
        for subject, recs in grouped.items():
            datasets: dict[str, list[CaseRecord]] = defaultdict(list)
            for record in recs:
                datasets[record.dataset_name].append(record)
            stats = self._stats(recs)
            report.per_subject_stats[subject] = stats
            report.per_dataset_stats[subject] = {
                name: stats.copy() if len(datasets) == 1 else self._stats(items)
                for name, items in datasets.items()
            }
        # build_class_report returns sorted list[dict]; index by subject for
        # the structured class_report attribute.
        rows = build_class_report(report, price_map=self.price_map)
        report.class_report = {row["subject"]: row for row in rows}
        report.issues_by_subject = self._issues_by_subject(records)
        return report

    def _stats(self, recs: list[CaseRecord]) -> dict[str, Any]:
        # Repeat rounds measure the same questions, not independent samples.
        questions: dict[tuple[str, str, str], list[float]] = defaultdict(list)
        for r in recs:
            questions[(r.dataset_name, r.task_name, r.case_id)].append(r.grade.score)
        means = [_mean(questions[key]) for key in sorted(questions)]
        ci_lo, ci_hi = _bootstrap_ci(means, n=self.bootstrap_n)
        scores = [r.grade.score for r in recs]
        compliance = [
            bool(r.grade.detail["format_compliant"])
            for r in recs if "format_compliant" in r.grade.detail
        ]
        latencies = sorted(r.duration_ms for r in recs if r.duration_ms)
        return {
            "mean_score": round(_mean(scores), 4),
            "std_dev_score": round(_pstdev(scores), 4),
            "ci_lower": round(ci_lo, 4),
            "ci_upper": round(ci_hi, 4),
            "pass_rate": round(sum(bool(r.grade.passed) for r in recs) / len(recs), 4),
            "case_count": len(recs),
            "unique_cases": len(questions),
            "error_count": sum(r.error is not None for r in recs),
            "timeout_count": sum("timeout" in (r.error or "").lower() for r in recs),
            "format_compliance": round(_mean(compliance), 4) if compliance else None,
            "latency_ms_median": round(median(latencies), 1) if latencies else None,
            "latency_ms_p95": (
                round(latencies[ceil(0.95 * len(latencies)) - 1], 1) if latencies else None
            ),
        }

    @staticmethod
    def _issues_by_subject(records: list[CaseRecord]) -> dict[str, list]:
        out: dict[str, list] = defaultdict(list)
        for r in records:
            out[r.subject_name].extend(r.issues)
        return dict(out)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def write(self, report: EvalReport, run_dir: str) -> dict[str, str]:
        """Write ``report.json`` + ``class_report.csv`` under *run_dir*.

        Returns the paths written.
        """
        stats_dir = os.path.join(run_dir, "stats")
        os.makedirs(stats_dir, exist_ok=True)
        report_path = os.path.join(stats_dir, "report.json")
        csv_path = os.path.join(stats_dir, "class_report.csv")

        payload = {
            "config_name": report.config_name,
            "rounds": report.rounds,
            "generated_at": report.generated_at,
            "per_subject_stats": report.per_subject_stats,
            "per_dataset_stats": report.per_dataset_stats,
            "class_report": report.class_report,
            "issues_by_subject": {
                k: [i for i in v] for k, v in report.issues_by_subject.items()
            },
        }
        with open(report_path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, default=_default, indent=2)

        dataset_path = os.path.join(stats_dir, "dataset_report.csv")
        dataset_rows = [
            {"subject": subject, "dataset": name, **stats}
            for subject, datasets in report.per_dataset_stats.items()
            for name, stats in datasets.items()
        ]
        for path, rows in (
            (csv_path, list(report.class_report.values())),
            (dataset_path, dataset_rows),
        ):
            if not rows:
                continue
            with open(path, "w", encoding="utf-8", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                for row in rows:
                    writer.writerow(row)

        return {
            "report_json": report_path,
            "class_report_csv": csv_path,
            "dataset_report_csv": dataset_path,
        }


def load_records_from_run_dir(run_dir: str) -> list[CaseRecord]:
    """Rehydrate all ``CaseRecord`` objects from a previous run directory.

    Walks ``{run_dir}/cases/round_*/*.jsonl`` including any stored traces.
    """
    from .runner import EvalRunner  # local import — avoid module cycle

    cases_root = os.path.join(run_dir, "cases")
    records: list[CaseRecord] = []
    if not os.path.isdir(cases_root):
        return records
    for round_dir in sorted(os.listdir(cases_root)):
        full = os.path.join(cases_root, round_dir)
        if not os.path.isdir(full):
            continue
        for fname in sorted(os.listdir(full)):
            if not fname.endswith(".jsonl"):
                continue
            for data in load_records(os.path.join(full, fname)):
                records.append(EvalRunner._record_from_dict(data))
    return records
