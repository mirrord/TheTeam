"""Tests for Subject adapters (agent / flowchart / team)."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from pithos import Flowchart
from pithos.agent import OllamaAgent
from pithos.conditions import AlwaysCondition
from pithos.eval import RunContext, SubjectSpec, TaskCase
from pithos.eval.subjects import (
    AgentSubject,
    FlowchartSubject,
    TeamSubject,
    build_subject,
)
from pithos.team import AgentTeam


def _mock_collector_snapshot():
    return {
        "token_usage": {
            "m": {
                "prompt_tokens": 2,
                "completion_tokens": 3,
                "total_response_time_ms": 40.0,
            }
        },
        "tool_calls": {},
        "memory": {},
        "flowchart_paths": [],
    }


# --------------------------------------------------------------------------
# AgentSubject
# --------------------------------------------------------------------------


def test_agent_subject_runs_injected_instance(monkeypatch):
    fake_agent = MagicMock(spec=OllamaAgent)
    fake_agent.send.return_value = "answer"

    # Patch MetricsCollector to a mock with a deterministic snapshot
    fake_collector = MagicMock()
    fake_collector.get_snapshot.return_value = _mock_collector_snapshot()
    monkeypatch.setattr("pithos.metrics.MetricsCollector", lambda: fake_collector)

    subject = AgentSubject("a1", {"instance": fake_agent})
    case = TaskCase(case_id="q1", task_type="free_form", prompt="2+2?")

    run = subject.run(case, RunContext())

    assert run.output == "answer"
    assert run.error is None
    assert run.subject_name == "a1"
    fake_agent.attach_metrics.assert_called_once_with(fake_collector)
    fake_agent.send.assert_called_once_with("2+2?")
    assert run.trace is not None
    assert run.trace.total_prompt_tokens == 2
    assert run.trace.total_completion_tokens == 3


def test_agent_subject_captures_exception_as_error(monkeypatch):
    fake_agent = MagicMock()
    fake_agent.send.side_effect = RuntimeError("boom")
    fake_collector = MagicMock()
    fake_collector.get_snapshot.return_value = _mock_collector_snapshot()
    monkeypatch.setattr("pithos.metrics.MetricsCollector", lambda: fake_collector)

    subject = AgentSubject("a1", {"instance": fake_agent})
    run = subject.run(
        TaskCase(case_id="q1", task_type="free_form", prompt="x"),
        RunContext(),
    )

    assert run.error is not None
    assert "RuntimeError" in run.error
    assert run.output == ""


@pytest.mark.parametrize("isolate", [True, False])
def test_agent_attempts_keep_setup_but_isolate_history_by_default(monkeypatch, isolate):
    calls = []

    def echo(self, messages, model, options):
        calls.append(self)
        yield "|".join(m["content"] for m in messages if m["role"] == "user"), None

    monkeypatch.setattr(OllamaAgent, "_raw_stream", echo)
    subject = AgentSubject("a", {"model": "stub"})
    case = TaskCase("q", "free_form", "ask", setup_prompts=["prime"])
    ctx = RunContext(extras={} if isolate else {"isolate_cases": False})

    assert subject.run(case, ctx).output == "prime|ask"
    second = subject.run(case, ctx)
    assert second.output == ("prime|ask" if isolate else "prime|ask|prime|ask")
    assert (calls[0] is not calls[2]) == isolate


def test_generation_timeout_is_an_error_only_during_eval(monkeypatch):
    agent = OllamaAgent("stub")
    agent.generation_timeout = 60
    observed = []
    now = [0.0]

    def slow_stream(messages, model, options):
        observed.append(agent.generation_timeout)
        now[0] += 10
        yield "partial", None
        yield " complete", None

    monkeypatch.setattr("time.monotonic", lambda: now[0])
    monkeypatch.setattr(agent, "_raw_stream", slow_stream)
    result = AgentSubject("a", {"instance": agent}).run(
        TaskCase("q", "free_form", "ask", setup_prompts=["prime"]),
        RunContext(extras={"timeout": 5}),
    )

    assert observed == [5]
    assert result.error and "TimeoutError" in result.error
    assert not result.output and not result.trace.completed
    assert not agent.contexts["default"].message_history
    assert agent.generation_timeout == 60
    agent.generation_timeout = 5
    assert agent.send("outside eval") == "partial"


def test_injected_agent_does_not_mix_eval_with_saved_conversations(monkeypatch):
    agent = OllamaAgent("stub", system_prompt="system")
    agent.history_store = MagicMock()
    agent.session_id = "user-session"
    monkeypatch.setattr(agent, "_raw_stream", lambda *args: iter([("reply", None)]))
    agent.send("personal")
    agent.history_store.reset_mock()
    seen = []

    def stream(messages, model, options):
        seen.extend(m["content"] for m in messages)
        yield "answer", None

    monkeypatch.setattr(agent, "_raw_stream", stream)
    run = AgentSubject("a", {"instance": agent}).run(
        TaskCase("q", "free_form", "ask"), RunContext()
    )
    assert run.error is None
    assert seen == ["system", "ask"]
    assert agent.contexts["default"].get_last_input() == "personal"
    agent.history_store.store_message.assert_not_called()


def test_isolated_runtime_closes_owned_agent_even_on_error(monkeypatch):
    agent = OllamaAgent("stub")
    close = MagicMock()
    monkeypatch.setattr(agent, "close", close)
    monkeypatch.setattr(agent, "send", MagicMock(side_effect=RuntimeError("failed")))
    monkeypatch.setattr("pithos.agent.build_agent", lambda **kwargs: agent)
    result = AgentSubject("a").run(TaskCase("q", "free_form", "ask"), RunContext())
    assert "failed" in result.error
    close.assert_called_once()


@pytest.mark.parametrize(
    "chunk",
    [
        SimpleNamespace(
            message=SimpleNamespace(content="reply"), prompt_eval_count=7, eval_count=3
        ),
        {"message": {"content": "reply"}, "prompt_eval_count": 7, "eval_count": 3},
        SimpleNamespace(
            message=SimpleNamespace(content="reply"),
            usage=SimpleNamespace(prompt_tokens=7, completion_tokens=3),
        ),
    ],
)
def test_ollama_token_usage_includes_setup_turns(monkeypatch, chunk):
    monkeypatch.setattr("pithos.agent.ollama_agent.chat", lambda **kwargs: [chunk])
    run = AgentSubject("a", {"model": "stub"}).run(
        TaskCase("q", "free_form", "ask", setup_prompts=["prime"]),
        RunContext(),
    )
    assert run.error is None
    assert run.trace.total_prompt_tokens == 14
    assert run.trace.total_completion_tokens == 6


# --------------------------------------------------------------------------
# FlowchartSubject
# --------------------------------------------------------------------------


def test_flowchart_subject_runs_injected_instance(monkeypatch):
    fake_flow = MagicMock()
    fake_flow.start_node = "start"
    fake_flow.run.return_value = "flow-result"
    fake_flow.get_execution_trace.return_value = SimpleNamespace(
        entries=[], completed=True
    )

    fake_collector = MagicMock()
    fake_collector.get_snapshot.return_value = _mock_collector_snapshot()
    monkeypatch.setattr("pithos.metrics.MetricsCollector", lambda: fake_collector)

    fake_agent = MagicMock()
    subject = FlowchartSubject(
        "f1",
        {"instance": fake_flow, "agents_instance": {"alpha": fake_agent}},
    )
    run = subject.run(
        TaskCase(case_id="q1", task_type="free_form", prompt="p"),
        RunContext(),
    )

    assert run.output == "flow-result"
    assert run.error is None
    fake_flow.attach_metrics.assert_called_once()
    fake_flow.enable_trace.assert_called_once()
    fake_flow.reset.assert_called_once()
    fake_flow.run.assert_called_once()
    fake_agent.attach_metrics.assert_called_once_with(fake_collector)


def test_flowchart_subject_requires_flowchart_name_when_no_instance():
    subject = FlowchartSubject("f1", {})
    with pytest.raises(ValueError, match="'flowchart' config key required"):
        subject.run(
            TaskCase(case_id="q1", task_type="free_form", prompt="x"),
            RunContext(),
        )


@pytest.fixture
def worker_flow():
    flow = Flowchart(MagicMock())
    flow.add_node("in", type="chatinput")
    flow.add_node("ask", type="agentprompt", agent="worker", prompt="{default}")
    flow.add_node("out", type="chatoutput")
    flow.add_edge("in", "ask", AlwaysCondition)
    flow.add_edge("ask", "out", AlwaysCondition)
    return flow


def test_flowchart_runs_real_graph_and_isolates_injected_agent(
    monkeypatch, worker_flow
):
    worker = OllamaAgent("worker")

    def echo(messages, model, options):
        assert worker.generation_timeout == 4
        yield "|".join(m["content"] for m in messages if m["role"] == "user"), None

    monkeypatch.setattr(worker, "_raw_stream", echo)
    subject = FlowchartSubject(
        "f", {"instance": worker_flow, "agents_instance": {"worker": worker}}
    )
    ctx = RunContext(extras={"timeout": 4})
    first = subject.run(TaskCase("a", "free_form", "ask", setup_prompts=["prime"]), ctx)
    assert first.error is None
    assert first.output == "prime|ask"
    assert first.trace.nodes and first.trace.completed
    assert subject.run(TaskCase("b", "free_form", "again"), ctx).output == "again"
    assert worker.generation_timeout is None


@pytest.mark.parametrize("max_steps,setup", [(1, []), (3, []), (3, ["prime"])])
def test_incomplete_flowchart_rejects_partial_turns(worker_flow, max_steps, setup):
    worker = MagicMock()
    worker.send.return_value = "answer"
    subject = FlowchartSubject(
        "f",
        {
            "instance": worker_flow,
            "agents_instance": {"worker": worker},
            "max_steps": max_steps,
        },
    )
    case = TaskCase("q", "free_form", "ask", setup_prompts=setup)
    run = subject.run(case, RunContext())
    assert run.error and "max_steps" in run.error
    assert run.output == ""
    assert not run.trace.completed
    assert run.trace.nodes[0].inputs["default"] == (setup or ["ask"])[0]
    assert worker.send.call_count == (1 if max_steps == 3 else 0)


# --------------------------------------------------------------------------
# TeamSubject
# --------------------------------------------------------------------------


def test_team_subject_runs_injected_team(monkeypatch):
    fake_team = MagicMock()
    fake_team.agents = {"a": MagicMock(), "b": MagicMock()}
    fake_team.run.return_value = "team-output"

    fake_collector = MagicMock()
    fake_collector.get_snapshot.return_value = _mock_collector_snapshot()
    monkeypatch.setattr("pithos.metrics.MetricsCollector", lambda: fake_collector)

    subject = TeamSubject("t1", {"instance": fake_team})
    run = subject.run(
        TaskCase(case_id="q1", task_type="free_form", prompt="p"),
        RunContext(),
    )

    assert run.output == "team-output"
    assert run.error is None
    for member in fake_team.agents.values():
        member.attach_metrics.assert_called_once_with(fake_collector)


def test_team_subject_requires_instance():
    subject = TeamSubject("t1", {})
    with pytest.raises(ValueError, match="preconstructed"):
        subject.run(
            TaskCase(case_id="q1", task_type="free_form", prompt="x"),
            RunContext(),
        )


@pytest.mark.parametrize("injected", [True, False])
def test_team_iterates_real_members_with_fresh_tasks(monkeypatch, injected):
    plans = []
    workers = []

    def stream(self, messages, model, options):
        assert self.generation_timeout == 3
        users = [m["content"] for m in messages if m["role"] == "user"]
        if model == "planner":
            plans.append([msg.split("Task:\n")[-1] for msg in users])
            yield '{"subtasks": []}', None
        else:
            workers.append(self)
            yield f"turn {len(users)}", None

    monkeypatch.setattr(OllamaAgent, "_raw_stream", stream)
    config = {"max_rounds": 1, "completion_check": False}
    if injected:
        team = AgentTeam("planner")
        team.add_agent("alice", "writer")
        config["instance"] = team
    else:
        config.update(coordinator_model="planner", workers={"alice": "writer"})
    subject = TeamSubject("t", config)
    ctx = RunContext(extras={"timeout": 3})
    first = subject.run(TaskCase("a", "free_form", "ask", setup_prompts=["prime"]), ctx)
    assert first.error is None
    assert first.output == "turn 2"
    second = subject.run(TaskCase("b", "free_form", "again"), ctx)
    assert second.output == "turn 1"
    assert plans == [["prime"], ["prime", "ask"], ["again"]]
    assert (workers[0] is workers[-1]) == injected
    if injected:
        assert not hasattr(team, "team_task")
        assert not team.workspaces["DEFAULT"].started


@pytest.mark.parametrize("fail", [True, False])
def test_isolated_native_team_preserves_active_task_and_ledger(monkeypatch, fail):
    team = AgentTeam("planner", init_context="existing")
    team.add_agent("alice", "writer")
    monkeypatch.setattr(team.agents["coordinator"], "send", lambda *args: "{}")
    team.set_shared_workspace("my workspace")
    team.set_team_task("original")
    workspace = team.workspaces["existing"]
    ledger = workspace.ledger
    replies = ["draft\nSTATUS: IN_PROGRESS", "#### 42\nSTATUS: DONE"]
    if fail:
        replies[1] = RuntimeError("worker failure")
    monkeypatch.setattr(team.agents["alice"], "send", MagicMock(side_effect=replies))
    subject = TeamSubject(
        "t", {"instance": team, "max_rounds": 2, "completion_check": False}
    )
    run = subject.run(TaskCase("q", "free_form", "ask"), RunContext())
    assert team.current_team_context == "existing"
    assert team.workspaces["existing"] is workspace
    assert workspace.workspace == "my workspace"
    assert team.team_task == workspace.team_task == "original"
    assert workspace.ledger is ledger and not ledger.notes
    if fail:
        assert run.error and "worker failure" in run.error
    else:
        assert run.error is None
        assert run.output == "#### 42"


def test_native_multi_worker_and_generic_teams_keep_aggregate_outputs(monkeypatch):
    team = AgentTeam("planner")
    team.add_agent("alice", "writer")
    team.add_agent("bob", "reviewer")
    monkeypatch.setattr(team.agents["coordinator"], "send", lambda *args: "{}")
    monkeypatch.setattr(team.agents["alice"], "send", lambda *args: "A\nSTATUS: DONE")
    monkeypatch.setattr(team.agents["bob"], "send", lambda *args: "B\nSTATUS: DONE")
    config = {"instance": team, "max_rounds": 1, "completion_check": False}
    case = TaskCase("q", "free_form", "ask")
    result = TeamSubject("t", config).run(case, RunContext())
    assert result.output == "alice: A\nSTATUS: DONE\nbob: B\nSTATUS: DONE"

    generic = MagicMock(spec=AgentTeam)
    generic.iterate.return_value = "alice: C\nSTATUS: DONE"
    result = TeamSubject("t", {"instance": generic}).run(case, RunContext())
    assert result.output == "alice: C\nSTATUS: DONE"


# --------------------------------------------------------------------------
# build_subject dispatch
# --------------------------------------------------------------------------


def test_build_subject_dispatches_by_type():
    spec_agent = SubjectSpec(name="a", type="agent", config={"model": "m"})
    spec_flow = SubjectSpec(name="f", type="flowchart", config={"flowchart": "x"})
    spec_team = SubjectSpec(name="t", type="team", config={})

    assert isinstance(build_subject(spec_agent), AgentSubject)
    assert isinstance(build_subject(spec_flow), FlowchartSubject)
    assert isinstance(build_subject(spec_team), TeamSubject)


def test_build_subject_rejects_unknown_type():
    with pytest.raises(ValueError, match="Unknown subject type"):
        build_subject(SubjectSpec(name="x", type="bogus", config={}))
