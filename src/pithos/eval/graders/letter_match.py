"""Grade multiple-choice accuracy separately from JSON format compliance."""

from __future__ import annotations

import json
import re
from string import ascii_uppercase
from typing import Any, Optional

from ..models import GradeResult, TaskCase
from .base import Grader


def extract_valid_json(string: str, letters: str = "ABCD") -> Optional[dict]:
    """Extract the last valid ``{"ANSWER": "<letter>"}`` block in *string*."""
    if not isinstance(string, str) or not string:
        return None
    string_clean = string.replace("\n", "")
    json_pattern = re.compile(r"\{.*?\}|\[.*?\]", re.DOTALL)
    potential_jsons = json_pattern.findall(string_clean)
    if not potential_jsons:
        return None
    potential_jsons.reverse()
    for pj in potential_jsons:
        try:
            valid_json = json.loads(pj)
        except json.JSONDecodeError:
            continue
        if not isinstance(valid_json, dict):
            continue
        valid_json = {k.upper(): v for k, v in valid_json.items()}
        if "ANSWER" not in valid_json:
            continue
        ans = valid_json["ANSWER"]
        if isinstance(ans, str) and len(ans) == 1 and ans in letters:
            return valid_json
    return None


class LetterMatchGrader(Grader):
    """Score 100 if the extracted letter matches *expected*, else 0."""

    grader_name = "letter_match"

    def grade(
        self,
        output: str,
        expected: Any,
        *,
        case: Optional[TaskCase] = None,
        ctx: Optional[Any] = None,
    ) -> GradeResult:
        expected_letter = (expected or "").upper() if isinstance(expected, str) else ""
        choices = case.metadata.get("choices") if case is not None else None
        letters = ascii_uppercase[:len(choices)] if choices else ascii_uppercase
        parsed = extract_valid_json(output or "", letters)
        letter = parsed["ANSWER"] if parsed else ""
        if not parsed and isinstance(output, str):
            plain = output.strip()
            if plain.isascii() and len(plain) == 1 and plain.upper() in letters:
                letter = plain.upper()
        passed = bool(letter) and letter == expected_letter
        return GradeResult(
            grader=self.grader_name,
            score=100.0 if passed else 0.0,
            passed=passed,
            detail={
                "extracted_letter": letter,
                "expected_letter": expected_letter,
                "parsed_json": parsed,
                "format_compliant": parsed is not None,
            },
        )
