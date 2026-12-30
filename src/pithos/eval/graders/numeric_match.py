"""Exact decimal comparison for GSM8K-style final answers."""

from __future__ import annotations

import re
from decimal import Decimal
from typing import Any, Optional

from ..models import GradeResult, TaskCase
from .base import Grader

_NUMBER = re.compile(r"[+-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)")
_ANSWER_PREFIX = re.compile(r"^(?:the\s+)?(?:final\s+)?answer(?:\s+is|:)\s*", re.I)


def parse_number(value: Any) -> Optional[Decimal]:
    """Accept only a single number, with optional thousands separators."""
    text = str(value).strip()
    if not _NUMBER.fullmatch(text):
        return None
    return Decimal(text.replace(",", ""))


def _final_answer(output: str) -> Optional[Decimal]:
    text = output.strip()
    if "####" in text:
        text = text.rsplit("####", 1)[1].strip()
    elif text:
        text = _ANSWER_PREFIX.sub("", text.splitlines()[-1].strip(), count=1)
    return parse_number(text.removesuffix("."))


class NumericMatchGrader(Grader):
    """Grade a marked final answer or a standalone number on the last line."""

    grader_name = "numeric_match"

    def grade(
        self,
        output: str,
        expected: Any,
        *,
        case: Optional[TaskCase] = None,
        ctx: Optional[Any] = None,
    ) -> GradeResult:
        answer = _final_answer(output or "")
        target = parse_number(expected)
        passed = answer is not None and answer == target
        return GradeResult(
            grader=self.grader_name,
            score=100.0 if passed else 0.0,
            passed=passed,
            detail={
                "extracted_number": str(answer) if answer is not None else None,
                "expected_number": str(target) if target is not None else None,
            },
        )
