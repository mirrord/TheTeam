"""Tests for datasets and tasks."""

import json
import random

import pytest

from pithos.eval import GraderSpec, TaskSpec
from pithos.eval.datasets import (
    FreeFormDataset,
    MultipleChoiceDataset,
    load_dataset,
)
from pithos.eval.datasets.base import build_dataset
from pithos.eval.tasks import FreeFormTask, MultipleChoiceTask, build_task

# --------------------------------------------------------------------------
# Datasets
# --------------------------------------------------------------------------


def _write_mc(tmp_path):
    data = [
        {
            "question": "Capital of France?",
            "correct_answer": "Paris",
            "multiple_choice": ["Paris", "Berlin", "Rome", "Madrid"],
        },
        {
            "question": "2 + 2?",
            "correct_answer": "4",
            "multiple_choice": ["3", "4", "5", "6"],
            "category": "math",
        },
    ]
    p = tmp_path / "mc.json"
    p.write_text(json.dumps(data), encoding="utf-8")
    return p


def test_multiple_choice_dataset_loads_cases(tmp_path):
    random.seed(0)
    p = _write_mc(tmp_path)
    ds = MultipleChoiceDataset(str(p), shuffle_choices=False)
    cases = list(ds.cases())
    assert len(cases) == 2
    c0 = cases[0]
    assert c0.case_id == "mc_0"
    assert c0.task_type == "multiple_choice"
    assert "Capital of France?" in c0.prompt
    assert c0.expected == "A"  # not shuffled — Paris is first
    assert c0.metadata["correct_answer"] == "Paris"
    assert cases[1].metadata.get("category") == "math"


def test_multiple_choice_dataset_rejects_record_with_missing_correct(tmp_path):
    bad = [
        {
            "question": "Q",
            "correct_answer": "Z",
            "multiple_choice": ["A", "B", "C", "D"],
        }
    ]
    p = tmp_path / "bad.json"
    p.write_text(json.dumps(bad), encoding="utf-8")
    ds = MultipleChoiceDataset(str(p), shuffle_choices=False)
    with pytest.raises(ValueError, match="correct_answer"):
        list(ds.cases())


def test_jsonl_streams_canonical_cases_and_reports_bad_line(tmp_path):
    path = tmp_path / "cache.jsonl"
    metadata = {"dataset": "mmlu", "subject": "math", "split": "test", "revision": "v1"}
    row = {
        "id": "mmlu:math:42",
        "type": "multiple_choice",
        "question": "2+3?",
        "choices": ["1", "2", "3", "4", "5"],
        "answer_index": 4,
        "metadata": metadata,
    }
    path.write_text(json.dumps(row) + "\ninvalid\n", encoding="utf-8")
    ds = build_dataset({"type": row["type"], "path": path, "shuffle_choices": False})
    cases = iter(ds)
    case = next(cases)
    assert case.case_id == row["id"]
    assert case.expected == "E"
    assert "E. 5" in case.prompt and "example" not in case.prompt
    assert metadata.items() <= case.metadata.items()
    assert case.metadata["correct_answer"] == "5"
    with pytest.raises(ValueError, match=r"cache\.jsonl.*2"):
        next(cases)


def test_mmlu_shuffle_is_repeatable_and_independent_of_row_order(tmp_path):
    path = tmp_path / "mmlu.jsonl"
    rows = [
        {"id": key, "question": "Q", "choices": list("abcdef"), "answer": 0}
        for key in ("x", "y")
    ]

    def load(**kwargs):
        spec = {"type": "multiple_choice", "path": path, **kwargs}
        return {c.case_id: c for c in build_dataset(spec).cases()}

    path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    state = random.getstate()
    cases = load()
    assert random.getstate() == state
    path.write_text("\n".join(map(json.dumps, reversed(rows))), encoding="utf-8")
    assert cases == load(seed=0)
    assert cases != load(seed=73)
    for case in cases.values():
        assert case.metadata["choices"]["ABCDEF".index(case.expected)] == "a"


@pytest.mark.parametrize(
    "changes",
    [
        {"id": ""},
        {"question": " "},
        {"type": "free_form"},
        {"metadata": []},
        {"answer_index": -1},
        {"answer_index": 2},
        {"answer_index": True},
        {"answer_index": "0"},
        {"choices": "ab"},
        {"choices": ["a", ""]},
        {"choices": ["a", 1]},
        {"choices": ["a"]},
        {"choices": [str(i) for i in range(27)]},
        {"answer": 1},
        {"correct_answer": "b"},
        {"multiple_choice": ["a", "b"]},
    ],
)
def test_invalid_mc_rows_are_identified(tmp_path, changes):
    path = tmp_path / "invalid.jsonl"
    row = {"id": "q1", "question": "Q", "choices": ["a", "b"], "answer_index": 0}
    path.write_text(json.dumps({**row, **changes}), encoding="utf-8")
    with pytest.raises(ValueError, match=r"invalid\.jsonl.*1"):
        list(MultipleChoiceDataset(path).cases())


def test_ambiguous_legacy_answer_rejected(tmp_path):
    path = tmp_path / "duplicates.json"
    row = {"question": "Q", "multiple_choice": ["a", "a"], "correct_answer": "a"}
    path.write_text(json.dumps([row]), encoding="utf-8")
    with pytest.raises(ValueError, match="correct_answer"):
        list(MultipleChoiceDataset(path).cases())


def test_gsm8k_jsonl_uses_stable_unique_ids_and_numeric_prompt(tmp_path):
    path = tmp_path / "gsm8k.jsonl"
    row = {
        "id": "gsm8k:test:9",
        "type": "free_form",
        "question": "How many?",
        "correct_answer": "1234",
        "metadata": {"dataset": "gsm8k", "split": "test", "revision": "v1"},
    }
    path.write_text("\n".join([json.dumps(row)] * 2), encoding="utf-8")
    cases = iter(FreeFormDataset(path))
    case = next(cases)
    assert case.case_id == row["id"]
    assert case.metadata == row["metadata"]
    assert case.expected == "1234"
    assert case.prompt.startswith("How many?") and "####" in case.prompt
    with pytest.raises(ValueError, match="duplicate"):
        next(cases)


@pytest.mark.parametrize("answer", [None, "", "2 or 3", "NaN"])
def test_invalid_gsm8k_answers_rejected(tmp_path, answer):
    path = tmp_path / "gsm8k.jsonl"
    row = {"question": "Q", "correct_answer": answer, "metadata": {"dataset": "gsm8k"}}
    path.write_text(json.dumps(row), encoding="utf-8")
    with pytest.raises(ValueError, match="correct_answer"):
        list(FreeFormDataset(path).cases())


def test_linguistic_picnic_table_answer():
    ds = build_dataset({"type": "multiple_choice", "builtin": "linguistic_basic"})
    case = next(c for c in ds.cases() if c.metadata["index"] == 12)
    assert case.metadata["human_answer"] == "Charlie"
    assert case.metadata["choices"]["ABCD".index(case.expected)] == "'Charlie'"


def test_multiple_choice_dataset_shuffle(tmp_path):
    p = _write_mc(tmp_path)
    random.seed(42)
    ds = MultipleChoiceDataset(str(p), shuffle_choices=True)
    cases = list(ds.cases())
    # The expected letter should still correspond to Paris.
    c = cases[0]
    idx = "ABCD".index(c.expected)
    assert c.metadata["choices"][idx] == "Paris"


def test_free_form_dataset(tmp_path):
    p = tmp_path / "ff.json"
    p.write_text(
        json.dumps(
            [
                {"question": "Hi?", "correct_answer": "Hello", "tag": "greet"},
            ]
        ),
        encoding="utf-8",
    )
    cases = list(FreeFormDataset(str(p)).cases())
    assert len(cases) == 1
    assert cases[0].prompt == "Hi?"
    assert cases[0].expected == "Hello"
    assert cases[0].metadata["tag"] == "greet"
    assert cases[0].case_id == "ff_0"


def test_load_dataset_dispatches():
    with pytest.raises(ValueError, match="Unknown dataset type"):
        load_dataset("bogus", "x.json")


def test_build_dataset_unknown():
    with pytest.raises(ValueError, match="Unknown dataset type"):
        build_dataset({"type": "bogus", "path": "x.json"})


def test_dataset_missing_file(tmp_path):
    ds = MultipleChoiceDataset(str(tmp_path / "missing.json"))
    with pytest.raises(FileNotFoundError):
        list(ds.cases())


# --------------------------------------------------------------------------
# Tasks
# --------------------------------------------------------------------------


def test_build_task_multiple_choice(tmp_path):
    p = _write_mc(tmp_path)
    spec = TaskSpec(
        name="mc",
        type="multiple_choice",
        dataset={"type": "multiple_choice", "path": str(p), "shuffle_choices": False},
        grader=GraderSpec(type="letter_match"),
    )
    task = build_task(spec)
    assert isinstance(task, MultipleChoiceTask)
    cases = list(task.cases())
    assert len(cases) == 2
    # Grade a correct candidate.
    result = task.grade(cases[0], '{"ANSWER": "A"}')
    assert result.passed is True


def test_build_task_free_form(tmp_path):
    p = tmp_path / "ff.json"
    p.write_text(
        json.dumps([{"question": "Q", "correct_answer": "yes"}]),
        encoding="utf-8",
    )
    spec = TaskSpec(
        name="ff",
        type="free_form",
        dataset={"type": "free_form", "path": str(p)},
        grader=GraderSpec(type="exact_match"),
    )
    task = build_task(spec)
    assert isinstance(task, FreeFormTask)
    cases = list(task.cases())
    r = task.grade(cases[0], "yes")
    assert r.passed is True


def test_build_task_rejects_unknown_type():
    spec = TaskSpec(
        name="x",
        type="nope",
        dataset={"type": "free_form", "path": "x"},
        grader=GraderSpec(type="exact_match"),
    )
    with pytest.raises(ValueError, match="Unknown task type"):
        build_task(spec)
