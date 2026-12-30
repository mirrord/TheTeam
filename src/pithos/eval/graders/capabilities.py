"""Output-only capability checks; no tool execution or external memory."""

from __future__ import annotations

import json
import re
from typing import Any, Optional

from ..models import GradeResult, TaskCase
from .base import Grader


class InstructionConstraintsGrader(Grader):
    """Check declarative constraints on space-separated ASCII words."""

    grader_name = "instruction_constraints"

    def grade(
        self,
        output: str,
        expected: dict[str, Any],
        *,
        case: Optional[TaskCase] = None,
        ctx: Optional[Any] = None,
    ) -> GradeResult:
        lines = (output or "").splitlines()
        prefix = expected.get("line_prefix", "")
        content = [line.removeprefix(prefix).strip(" ") for line in lines]
        words = " ".join(content).split()
        failed = []
        if not lines or not all(
            re.fullmatch(r"[A-Za-z]+(?: +[A-Za-z]+)*", line) for line in content
        ):
            failed.append("word_format")
        checks = {
            "lines": len(lines),
            "words": len(words),
            "first": words[0] if words else "",
            "last": words[-1] if words else "",
            "initials": "".join(line[:1] for line in content),
            "lowercase": all(word.islower() for word in words),
            "uppercase": all(word.isupper() for word in words),
            "line_prefix": prefix if all(s.startswith(prefix) for s in lines) else None,
            "occurrences": {
                word: words.count(word) for word in expected.get("occurrences", {})
            },
        }
        failed.extend(
            key for key, value in expected.items()
            if key not in checks or checks[key] != value
        )
        return GradeResult(
            grader=self.grader_name,
            score=0.0 if failed else 100.0,
            passed=not failed,
            detail={"failed": failed},
        )


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return obj


class ToolSelectionGrader(Grader):
    """Match one synthetic choice and its typed arguments, never a live call."""

    grader_name = "tool_selection"

    def grade(
        self,
        output: str,
        expected: dict[str, Any],
        *,
        case: Optional[TaskCase] = None,
        ctx: Optional[Any] = None,
    ) -> GradeResult:
        failed = []
        try:
            choice = json.loads(output or "", object_pairs_hook=_unique_object)
            if not isinstance(choice, dict) or set(choice) != {"tool", "arguments"}:
                failed.append("shape")
            else:
                if choice["tool"] != expected["tool"]:
                    failed.append("tool")
                # Python equates True, 1 and 1.0, even in nested lists and dicts.
                args = json.dumps(choice["arguments"], sort_keys=True, allow_nan=False)
                if args != json.dumps(expected["arguments"], sort_keys=True):
                    failed.append("arguments")
        except (ValueError, RecursionError):
            failed.append("invalid_json")
        return GradeResult(
            grader=self.grader_name,
            score=0.0 if failed else 100.0,
            passed=not failed,
            detail={"failed": failed},
        )


class ContextRecallGrader(Grader):
    """Require all current facts in order; ignore case and whitespace variations."""

    grader_name = "context_recall"

    @staticmethod
    def _facts(text: str) -> list[str]:
        return [" ".join(fact.casefold().split()) for fact in text.split("|")]

    def grade(
        self,
        output: str,
        expected: str,
        *,
        case: Optional[TaskCase] = None,
        ctx: Optional[Any] = None,
    ) -> GradeResult:
        actual = self._facts(output or "")
        facts = self._facts(expected)
        passed = all(facts) and actual == facts
        return GradeResult(
            grader=self.grader_name,
            score=100.0 if passed else 0.0,
            passed=passed,
            detail={"expected_facts": facts, "actual_facts": actual},
        )
