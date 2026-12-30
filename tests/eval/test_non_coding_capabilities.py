"""Offline checks for the instruction, tool-selection and in-context suites."""

import json

import pytest

from pithos.eval.config import SUITES, EvalConfig, expand_tasks
from pithos.eval.models import RunContext
from pithos.eval.tasks import build_task


def _task(name):
    config = EvalConfig.from_dict({"suite": name, "offline": True})
    return build_task(config.tasks[name])


def test_capability_suites_compose_with_existing_tasks():
    names = ("instructions", "tool-selection", "recall")
    assert SUITES["capabilities"] == names
    assert expand_tasks({"suite": list(names)}) == expand_tasks({"suite": "capabilities"})
    explicit = {"type": "free_form", "dataset": {"path": "custom.json"}}
    tasks = expand_tasks({
        "tasks": {"custom": explicit},
        "suite": ["smoke", "reasoning", "capabilities"],
    })
    assert tasks["custom"] == explicit
    assert list(tasks) == [
        "custom", "linguistic_basic", "mmlu", "arc-challenge", "gsm8k", *names,
    ]
    with pytest.raises(ValueError, match="Duplicate task"):
        expand_tasks({"suite": ["capabilities", "instructions"]})


def test_instruction_constraints_accept_alternatives_and_reject_near_misses():
    examples = {
        "bookends": ("open the small blue gate now", "open the small gate now"),
        "lines": ("- Oak\n- Fir\n- Elm", "- Oak\nFir\n- Elm"),
        "repeat": ("echo echo bell", "echo echo echo"),
        "caps": ("COLD CLEAR SKY", "Cold CLEAR SKY"),
        "acrostic": ("Red\nInk\nMap", "Red\nIce\nOak"),
        "omit": ("red green gold", "red blue gold"),
    }
    task = _task("instructions")
    cases = {case.case_id: case for case in task.cases()}
    assert cases.keys() == examples.keys()
    for name, (valid, invalid) in examples.items():
        case = cases[name]
        result = task.grade(case, valid, RunContext())
        assert result.passed and result.score == 100, name
        for reply in (invalid, "", valid + "\nExtra"):
            result = task.grade(case, reply)
            assert not result.passed and result.score == 0, name
            assert result.detail["failed"]
    assert task.grade(cases["bookends"], "open a different green door now").passed
    assert not task.grade(cases["repeat"], "echo echoed bell").passed
    assert not task.grade(cases["caps"], "123 456 SKY").passed
    assert not task.grade(cases["lines"], "- Oak\n\n- Fir\n- Elm").passed


def test_tool_choices_are_data_not_calls():
    task = _task("tool-selection")
    cases = list(task.cases())
    assert len(cases) >= 6
    assert any(case.expected["tool"] is None for case in cases)
    for case in cases:
        assert not case.setup_prompts
        assert "do not invoke" in case.prompt.lower()
        # Describing the abstention option only on negative cases gives them away.
        assert "null" in case.prompt and "{}" in case.prompt
        expected = case.expected
        choice = expected["tool"]
        if choice is not None:
            assert choice in case.prompt
        answer = json.dumps(expected, sort_keys=True, indent=2)
        assert task.grade(case, answer, RunContext()).passed
        for bad in (
            "",
            "No tool",
            json.dumps({"tool": "other", "arguments": expected["arguments"]}),
            json.dumps({"tool": choice}),
            json.dumps({**expected, "extra": 1}),
            json.dumps({"tool": choice, "arguments": {**expected["arguments"], "x": 0}}),
            json.dumps([expected, expected]),
            answer + answer,
            f"```tool_call\n{answer}\n```",
        ):
            result = task.grade(case, bad)
            assert not result.passed and result.score == 0


def test_tool_selection_checks_argument_types_and_duplicate_keys():
    task = _task("tool-selection")
    case = next(case for case in task.cases() if case.case_id == "reserve")
    answer = '{"tool":"reserve_pod","arguments":{"pod":"C","seats":1,"quiet":true}}'
    assert task.grade(case, answer).passed
    for incorrect in (
        answer.replace("true", "1"),
        answer.replace("true", '"true"'),
        answer.replace(":1", ":true"),
        answer.replace(":1", ":1.0"),
        answer.replace(":1", ':"1"'),
        answer.replace(":1", ':2,"seats":1'),
        answer.replace('"C"', '"B"'),
        '{"tool":null,"arguments":{}}',
    ):
        assert not task.grade(case, incorrect).passed


def test_context_recall_requires_all_current_facts_and_nothing_else():
    task = _task("recall")
    cases = list(task.cases())
    assert len(cases) >= 6
    for case in cases:
        assert len(case.setup_prompts) >= 3
        facts = case.expected.split("|")
        assert len(facts) >= 2
        assert all(any(fact in turn for turn in case.setup_prompts) for fact in facts)
        assert task.grade(case, " | ".join(facts).upper()).passed
        for incorrect in ("", facts[0], "|".join(reversed(facts)), case.expected + "|old"):
            assert not task.grade(case, incorrect).passed
    case = cases[0]
    assert task.grade(case, "Mira|Dock 8").passed
    for stale in ("Mira|Dock 3", "Mira|Dock 3 or Dock 8", "not Mira|Dock 8"):
        assert not task.grade(case, stale).passed
