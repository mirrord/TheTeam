"""Smoke tests for the ``pithos-eval`` CLI."""

from __future__ import annotations

import json
import os

import pytest
import yaml

from pithos.eval.cli import build_parser, main


def test_cli_no_command_prints_help(capsys):
    rc = main([])
    out = capsys.readouterr().out
    assert rc == 1
    assert "pithos-eval" in out


def test_cli_list_configs(tmp_path, capsys):
    cfg_dir = tmp_path / "configs"
    cfg_dir.mkdir()
    (cfg_dir / "a.yaml").write_text("name: a\nsubjects: {}\ntasks: {}\n")
    (cfg_dir / "b.yml").write_text("name: b\nsubjects: {}\ntasks: {}\n")
    rc = main(["list-configs", "--dir", str(cfg_dir)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "a.yaml" in out
    assert "b.yml" in out


def test_cli_list_configs_empty(tmp_path, capsys):
    rc = main(["list-configs", "--dir", str(tmp_path / "nope")])
    out = capsys.readouterr().out
    assert rc == 0
    assert "No eval configs" in out


def test_price_table_is_not_a_run(tmp_path, capsys):
    price = tmp_path / "model_prices.yaml"
    price.write_text("local: {prompt_per_1k: 0}\n")
    assert main(["list-configs", "--dir", str(tmp_path)]) == 0
    assert "model_prices" not in capsys.readouterr().out
    assert main(["run", "--config", str(price), "--dry-run"]) != 0
    assert "subject" in capsys.readouterr().err


def test_suite_cli_fresh_resume_and_model_change(tmp_path, monkeypatch, capsys):
    from pithos.eval import SubjectRun

    calls = []

    def fake(self, case, ctx):
        calls.append(case.case_id)
        return SubjectRun(self.name, case.case_id, case.expected)

    monkeypatch.setattr("pithos.eval.subjects.agent.AgentSubject.run", fake)
    args = [
        "run", "--model", "qwen3.8:latest", "--suite", "smoke",
        "--rounds", "1", "--sample-size", "2", "--seed", "19",
        "--output-dir", str(tmp_path),
    ]
    assert main(args) == 0
    folder, = tmp_path.iterdir()
    report = json.loads((folder / "stats" / "report.json").read_text())
    assert len(calls) == 2
    assert report["class_report"]["qwen3.8:latest"]["accuracy_mean"] == 100
    assert main([*args, "--resume", str(folder)]) == 0
    assert len(calls) == 2
    assert main(args) == 0
    assert len(list(tmp_path.iterdir())) == 2 and calls[2:] == calls[:2]
    args[2] = "different"
    assert main([*args, "--resume", str(folder)]) != 0
    assert "resume" in capsys.readouterr().err


@pytest.mark.parametrize("use_yaml", [False, True])
def test_llamacpp_server_run_forwards_model_and_endpoint(tmp_path, monkeypatch, use_yaml):
    from io import BytesIO

    model = "Qwen3.8-27B-UD-Q3_K_XL"
    url = "http://127.0.0.1:8123/v1"
    requests = []

    def respond(request, timeout):
        requests.append((request.full_url, json.loads(request.data)))
        return BytesIO(
            b'data: {"choices":[{"delta":{"content":"A"}}]}\n'
            b'data: {"choices":[],"usage":{"prompt_tokens":8,"completion_tokens":1}}\n'
            b'data: [DONE]\n'
        )

    monkeypatch.setattr("urllib.request.urlopen", respond)
    if use_yaml:
        config = tmp_path / "server.yaml"
        config.write_text(yaml.safe_dump({
            "subjects": {"qwen": {
                "model": model, "provider": "llamacpp", "base_url": url,
                "backend_options": {"top_k": 15},
            }},
            "suite": "smoke",
        }))
        source = ["--config", str(config)]
    else:
        source = ["--model", model, "--provider", "llama.cpp", "--base-url", url]
    assert main(["run", *source, "--rounds", "1", "--max-cases", "1",
                 "--output-dir", str(tmp_path)]) == 0
    (endpoint, body), = requests
    assert endpoint == url + "/chat/completions"
    assert body["model"] == model
    if use_yaml:
        assert body["top_k"] == 15
    case_file, = tmp_path.glob("*/cases/round_1/*.jsonl")
    record = json.loads(case_file.read_text(encoding="utf-8"))
    assert record["trace"]["total_prompt_tokens"] == 8
    assert record["trace"]["total_completion_tokens"] == 1


def test_run_rejects_ignored_server_url(capsys):
    assert main(["run", "--model", "qwen", "--provider", "ollama",
                 "--base-url", "http://127.0.0.1:8080"]) == 1
    assert "--base-url" in capsys.readouterr().err


def test_catalog_preview_and_offline_reasoning(tmp_path, monkeypatch, capsys):
    from pithos.eval import SubjectRun

    requests = []

    def local(name, *, cache_dir, offline):
        requests.append((name, offline))
        path = tmp_path / f"{name}.jsonl"
        row = {"id": name, "question": "Example?", "metadata": {"dataset": name}}
        if name == "gsm8k":
            row.update(type="free_form", correct_answer="42")
        else:
            row.update(type="multiple_choice", choices=["No", "Yes"], answer_index=1)
        path.write_text(json.dumps(row) + "\n", encoding="utf-8")
        return path

    monkeypatch.setattr("pithos.eval.datasets.catalog.ensure_dataset", local)
    monkeypatch.setattr(
        "pithos.eval.subjects.agent.AgentSubject.run",
        lambda self, case, ctx: SubjectRun(self.name, case.case_id, "#### 42" if case.case_id == "gsm8k" else "B"),
    )
    assert main(["datasets", "install", "mmlu", "gsm8k"]) == 0
    assert main(["datasets", "preview", "mmlu", "--limit", "1", "--offline"]) == 0
    assert "Example?" in capsys.readouterr().out
    assert main([
        "run", "--model", "qwen", "--suite", "reasoning", "--offline",
        "--output-dir", str(tmp_path), "--rounds", "1",
    ]) == 0
    report_path, = tmp_path.glob("*/stats/report.json")
    report = json.loads(report_path.read_text())
    assert set(report["per_dataset_stats"]["qwen"]) == {"mmlu", "arc-challenge", "gsm8k"}
    assert report["class_report"]["qwen"]["macro_accuracy"] == 100
    assert requests[:2] == [("mmlu", False), ("gsm8k", False)]
    assert len(requests) == 6 and all(offline for _, offline in requests[2:])


def test_compare_uses_registered_agents(tmp_path, monkeypatch):
    from pithos.eval import SubjectRun

    monkeypatch.setattr("pithos.ConfigManager.get_config", lambda *args: {"model": "local"})
    monkeypatch.setattr(
        "pithos.eval.subjects.agent.AgentSubject.run",
        lambda self, case, ctx: SubjectRun(self.name, case.case_id, self.config["agent"]),
    )
    assert main([
        "compare", "one", "two", "--suite", "smoke", "--max-cases", "1",
        "--output-dir", str(tmp_path), "--rounds", "1",
    ]) == 0
    report_path, = tmp_path.glob("*/stats/report.json")
    assert set(json.loads(report_path.read_text())["class_report"]) == {"one", "two"}


def test_cli_list_suites(capsys):
    rc = main(["list-suites"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "multiple_choice" in out
    assert "free_form" in out


def test_cli_report_missing_dir_errors(tmp_path, capsys):
    rc = main(["report", "--run-dir", str(tmp_path / "ghost")])
    err = capsys.readouterr().err
    assert rc == 1
    assert "No case records" in err


def test_cli_report_aggregates_existing_jsonl(tmp_path, capsys):
    from pithos.eval import CaseRecord, EvalTrace, GradeResult, TraceNode
    from pithos.eval.serde import dump_record

    cases_dir = tmp_path / "cases" / "round_1"
    cases_dir.mkdir(parents=True)
    rec = CaseRecord(
        subject_name="alpha",
        case_id="q1",
        round_num=1,
        task_type="free_form",
        output="x",
        grade=GradeResult(grader="g", score=90.0, passed=True),
        trace=EvalTrace(
            subject_name="alpha",
            case_id="q1",
            nodes=[TraceNode(step=0, node_id="n", node_type="A")],
        ),
        metrics_snapshot={},
    )
    (cases_dir / "alpha__stub.jsonl").write_text(
        dump_record(rec) + "\n", encoding="utf-8"
    )

    rc = main(["report", "--run-dir", str(tmp_path)])
    out = capsys.readouterr().out
    assert rc == 0
    assert os.path.exists(tmp_path / "stats" / "report.json")
    assert "alpha" in out


def test_cli_run_end_to_end(tmp_path, monkeypatch, capsys):
    """Run a tiny config through the CLI using a stubbed subject + task."""
    # Write a YAML config with an "agent" subject + a "free_form" task; the
    # actual subject/task instances are injected via monkeypatching the
    # build dispatchers below so the test doesn't need Ollama.
    from datetime import datetime

    from pithos.eval import (
        EvalTrace,
        GradeResult,
        RunContext,
        SubjectRun,
        TaskCase,
        TraceNode,
    )
    from pithos.eval.subjects.base import Subject

    class _Subj(Subject):
        def run(self, case, ctx):
            now = datetime.now()
            return SubjectRun(
                subject_name=self.name,
                case_id=case.case_id,
                output="ans",
                metrics=None,
                trace=EvalTrace(
                    subject_name=self.name,
                    case_id=case.case_id,
                    nodes=[TraceNode(step=0, node_id="n", node_type="agent")],
                    total_response_time_ms=1.0,
                ),
                started_at=now,
                ended_at=now,
            )

    class _Task:
        name = "stub"

        def cases(self):
            return [
                TaskCase(
                    case_id="q1", task_type="free_form", prompt="p", expected="ans"
                )
            ]

        def grade(self, case, output, ctx=None):
            return GradeResult(grader="g", score=100.0, passed=True)

    monkeypatch.setattr(
        "pithos.eval.runner.EvalRunner._build_subjects",
        lambda self: {"alpha": _Subj("alpha")},
    )
    monkeypatch.setattr(
        "pithos.eval.runner.EvalRunner._build_tasks",
        lambda self: {"stub": _Task()},
    )

    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "name": "cli_test",
                "subjects": {"alpha": {"type": "agent"}},
                "tasks": {
                    "stub": {
                        "type": "free_form",
                        "dataset": {"type": "free_form", "path": "ignored"},
                        "grader": {"type": "exact_match"},
                    }
                },
                "execution": {"rounds": 1, "parallelism": 1},
                "output": {"base_dir": str(tmp_path / "out")},
            }
        )
    )

    rc = main(["run", "--config", str(cfg_path)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "alpha" in out
    # Stats file should exist under the timestamped run dir.
    run_root = tmp_path / "out"
    found_stats = [
        os.path.join(dp, fn)
        for dp, _, fns in os.walk(run_root)
        for fn in fns
        if fn == "report.json"
    ]
    assert len(found_stats) == 1


def test_cli_parser_accepts_all_subcommands():
    parser = build_parser()
    for cmd in ["run", "report", "list-configs", "list-suites", "analyze"]:
        # Just verify each subparser exists.
        action = next(
            a for a in parser._subparsers._group_actions if hasattr(a, "choices")
        )
        assert cmd in action.choices
