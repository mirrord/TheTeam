"""Tool-trace grader — checks recorded tool calls against expectations.

Given a trace (looked up from ``ctx.extras["trace"]``) and an
``expected_tools`` list (from :attr:`TaskCase.expected` or
``case.metadata["expected_tools"]``), score how well the subject's tool
usage matched:

* If ``ordered=True`` — require the successful events in order. Per-tool
  summaries cannot establish a sequence of calls.
* Otherwise — score by the fraction of expected tools that appear in
  the recorded calls (set overlap).

Unexpected extra tools are reported in :attr:`GradeResult.detail` but do
not lower the score unless ``penalize_extras=True``. Case metadata may
override grader defaults, including for cases that prohibit all tools.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Optional

from ..models import GradeResult, TaskCase
from .base import Grader


def _counts(call: dict) -> tuple[int, int, int]:
    """Count attempts, creditable calls and failures in a per-tool summary."""
    failed = int(call.get("failures") or 0)
    succeeded = int(call.get("successes") or 0)
    total = max(failed + succeeded, int(call.get("total_calls") or 0))
    if call.get("success") is False:
        return total, 0, total
    if "successes" not in call:
        succeeded = total - failed
    return total, succeeded, failed


class ToolTraceGrader(Grader):
    grader_name = "tool_trace"

    def _expected_tools(self, expected: Any, case: Optional[TaskCase]) -> list[str]:
        if isinstance(expected, dict) and "tools" in expected:
            return [str(t) for t in expected["tools"]]
        if isinstance(expected, (list, tuple)):
            return [str(t) for t in expected]
        if case is not None:
            tools = case.metadata.get("expected_tools")
            if tools:
                return [str(t) for t in tools]
        return []

    def grade(
        self,
        output: str,
        expected: Any,
        *,
        case: Optional[TaskCase] = None,
        ctx: Optional[Any] = None,
    ) -> GradeResult:
        expected_tools = self._expected_tools(expected, case)
        trace = None
        if ctx is not None and hasattr(ctx, "extras"):
            trace = ctx.extras.get("trace")

        metadata = case.metadata if case is not None else {}
        options = {**self.config, **metadata}
        if isinstance(expected, dict):
            options.update(expected)
        ordered = bool(options.get("ordered", False))
        penalize_extras = bool(options.get("penalize_extras", False))
        if trace is None:
            return GradeResult(
                grader=self.grader_name,
                score=0.0,
                passed=False,
                detail={
                    "error": "Missing tool trace",
                    "recorded": [],
                    "expected": expected_tools,
                },
            )

        recorded: list[str] = []
        credited: list[str] = []
        attempts: Counter[str] = Counter()
        failures: Counter[str] = Counter()
        aggregate = False
        if trace is not None:
            for node in trace.nodes:
                for call in node.tool_calls:
                    name = call.get("tool") if isinstance(call, dict) else None
                    if not name:
                        continue
                    name = str(name)
                    if call.keys() & {"successes", "failures", "total_calls"}:
                        total, succeeded, failed = _counts(call)
                        if not total:
                            continue
                        aggregate = True
                    else:
                        total = 1
                        failed = int(call.get("success") is False)
                        succeeded = 1 - failed
                    recorded.append(name)
                    attempts[name] += total
                    if failed:
                        failures[name] += failed
                    if succeeded:
                        credited.append(name)

        order_available = trace is not None and (
            not aggregate or sum(attempts.values()) <= 1
        )
        expected_set = set(expected_tools)
        if ordered and order_available:
            required = Counter(expected_tools)
            extras = sorted((attempts - required).elements())
            missing = sorted((required - Counter(credited)).elements())
        else:
            missing = sorted(expected_set - set(credited))
            extras = sorted(attempts.keys() - expected_set)

        if not expected_tools:
            score = 0.0 if penalize_extras and recorded else 100.0
        elif ordered:
            events = iter(credited)
            matches = order_available and all(t in events for t in expected_tools)
            score = 100.0 if matches and not (penalize_extras and extras) else 0.0
        else:
            score = 100.0 * (len(expected_set) - len(missing)) / len(expected_set)
            if penalize_extras and extras:
                score = max(0.0, score - 25.0 * len(extras))

        return GradeResult(
            grader=self.grader_name,
            score=round(score, 2),
            passed=score >= 100.0,
            detail={
                "recorded": recorded,
                "expected": expected_tools,
                "missing": missing,
                "unexpected": extras,
                "ordered": ordered,
                "order_available": order_available,
                "penalize_extras": penalize_extras,
                "failures": dict(failures),
            },
        )
