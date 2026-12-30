"""Multiple-choice and free-form cases from JSON arrays or streamed JSONL."""

from __future__ import annotations

import json
import random
from pathlib import Path
from string import ascii_uppercase
from typing import Iterable, Optional

from ..graders.numeric_match import parse_number
from ..models import TaskCase
from .base import Dataset


class JsonDataset(Dataset):
    """Cache legacy JSON arrays, but reopen JSONL files on each iteration."""

    def __init__(self, path: str) -> None:
        self.path = Path(path)
        self._raw: Optional[list[dict]] = None

    def _load_raw(self) -> Iterable[dict]:
        if self.path.suffix.lower() == ".jsonl":
            with self.path.open(encoding="utf-8") as stream:
                for number, line in enumerate(stream, 1):
                    try:
                        yield json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise ValueError(
                            f"{self.path} line {number}: {exc.msg}"
                        ) from exc
            return
        if self._raw is None:
            if not self.path.exists():
                raise FileNotFoundError(f"Dataset file not found: {self.path}")
            with self.path.open("r", encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, list):
                raise ValueError(
                    f"Dataset {self.path} root must be a list, "
                    f"got {type(data).__name__}"
                )
            self._raw = data
        yield from self._raw

    def _questions(
        self, task_type: str, prefix: str
    ) -> Iterable[tuple[str, str, dict, dict]]:
        seen: set[str] = set()
        for idx, item in enumerate(self._load_raw()):
            source = f"{self.path} row {idx + 1}"
            if not isinstance(item, dict):
                raise ValueError(f"{source}: expected an object")
            if item.get("type", task_type) != task_type:
                raise ValueError(f"{source}: expected type {task_type!r}")
            case_id = item.get("id", f"{prefix}_{idx}")
            if not isinstance(case_id, str) or not case_id.strip():
                raise ValueError(f"{source}: id must be a nonempty string")
            if case_id in seen:
                raise ValueError(f"{source}: duplicate id {case_id!r}")
            seen.add(case_id)
            question = item.get("question")
            if not isinstance(question, str) or not question.strip():
                raise ValueError(f"{source}: question must be a nonempty string")
            metadata = item.get("metadata", {})
            if not isinstance(metadata, dict):
                raise ValueError(f"{source}: metadata must be an object")
            fields = {
                k: v
                for k, v in item.items()
                if k not in ("id", "type", "question", "metadata")
            }
            yield case_id, question.strip(), fields, metadata


class MultipleChoiceDataset(JsonDataset):
    """Accept legacy text answers, canonical indices or MMLU integer answers."""

    LETTERS = ascii_uppercase

    def __init__(
        self, path: str, shuffle_choices: bool = True, seed: int = 0
    ) -> None:
        super().__init__(path)
        self.shuffle_choices = shuffle_choices
        self.seed = seed

    @staticmethod
    def _options(fields: dict) -> tuple[list[str], int]:
        if ("multiple_choice" in fields) == ("choices" in fields):
            raise ValueError("provide exactly one of multiple_choice or choices")
        legacy = "multiple_choice" in fields
        options = fields.pop("multiple_choice" if legacy else "choices")
        if (
            not isinstance(options, list)
            or not 2 <= len(options) <= len(ascii_uppercase)
            or not all(isinstance(s, str) and s.strip() for s in options)
        ):
            raise ValueError("choices must contain 2–26 nonempty strings")
        choices = [s.strip() for s in options]
        keys = fields.keys() & {"answer", "answer_index", "correct_answer"}
        if legacy:
            if keys != {"correct_answer"}:
                raise ValueError("multiple_choice requires only correct_answer")
            correct = fields.pop("correct_answer")
            if not isinstance(correct, str) or choices.count(correct.strip()) != 1:
                raise ValueError("correct_answer must match exactly one choice")
            return choices, choices.index(correct.strip())
        if keys not in ({"answer"}, {"answer_index"}):
            raise ValueError("choices require exactly one of answer_index or answer")
        index = fields.pop(keys.pop())
        if type(index) is not int or not 0 <= index < len(choices):
            raise ValueError("answer_index or answer must be a zero-based index")
        return choices, index

    def cases(self) -> Iterable[TaskCase]:
        rows = self._questions("multiple_choice", "mc")
        for number, (case_id, question, fields, metadata) in enumerate(rows, 1):
            try:
                options, answer_index = self._options(fields)
            except ValueError as exc:
                source = f"{self.path} row {number} ({case_id})"
                raise ValueError(f"{source}: {exc}") from exc
            order = list(range(len(options)))
            if self.shuffle_choices:
                random.Random(f"{self.seed}:{case_id}").shuffle(order)
            choices = [options[i] for i in order]
            correct_letter = self.LETTERS[order.index(answer_index)]
            rendered = "\n".join(
                f"{letter}. {choice}" for letter, choice in zip(self.LETTERS, choices)
            )
            prompt = (
                "QUESTION\n"
                f"{question}\n\n"
                "ANSWERS\n"
                f"{rendered}\n\n"
                'Return a JSON object with the key "ANSWER" and the single '
                "letter of the correct choice as its value."
            )
            yield TaskCase(
                case_id=case_id,
                task_type="multiple_choice",
                prompt=prompt,
                expected=correct_letter,
                metadata={
                    **fields,
                    **metadata,
                    "choices": choices,
                    "correct_answer": options[answer_index],
                },
            )


class FreeFormDataset(JsonDataset):
    """Free-form dataset.

    Each record needs ``question`` and ``correct_answer``; any remaining
    keys are stored on :attr:`TaskCase.metadata`.
    """

    def cases(self) -> Iterable[TaskCase]:
        rows = self._questions("free_form", "ff")
        for number, (case_id, question, fields, metadata) in enumerate(rows, 1):
            source = f"{self.path} row {number} ({case_id})"
            if fields.keys() & {"answer", "answer_index", "choices"}:
                raise ValueError(f"{source}: expected free_form correct_answer")
            answer = fields.pop("correct_answer", None)
            if answer is None or (isinstance(answer, str) and not answer.strip()):
                raise ValueError(f"{source}: missing correct_answer")
            metadata = {**fields, **metadata}
            if str(metadata.get("dataset", "")).lower() == "gsm8k":
                if not isinstance(answer, str) or parse_number(answer) is None:
                    raise ValueError(
                        f"{source}: correct_answer must be a numeric string"
                    )
                question += "\n\nEnd your response with a final line: #### number"
            yield TaskCase(
                case_id=case_id,
                task_type="free_form",
                prompt=question,
                expected=answer,
                metadata=metadata,
            )


def load_dataset(dataset_type: str, path: str, **kwargs) -> Dataset:
    """Convenience factory used by tests and the CLI."""
    if dataset_type == "multiple_choice":
        return MultipleChoiceDataset(path, **kwargs)
    if dataset_type == "free_form":
        return FreeFormDataset(path)
    raise ValueError(f"Unknown dataset type: {dataset_type!r}")
