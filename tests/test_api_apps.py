"""Tests for the WebGUI app registry and dedicated tool pages."""

import time
from pathlib import Path
from unittest.mock import Mock

import pytest
import yaml

from theteam.api import chat
from theteam.server import create_app
from theteam.services.chat_service import ChatService


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(chat, "chat_service", ChatService(tmp_path / "history"))
    registry = tmp_path / "apps.yaml"
    registry.write_text(
        "- {id: coding, label: Coding Harness, kind: agent, target: code_harness, page: coding}\n"
        "- {id: research, label: Web Researcher, kind: tool, target: web-research, page: research}\n"
        "- {id: review, label: Review, kind: flowchart, target: review}\n"
        "- {id: story, label: Story Writer, kind: tool, target: craft-write, page: story}\n"
        "- {id: image, label: Image Generator, kind: tool, target: prompt2image, page: image}\n",
        encoding="utf-8",
    )
    app, _ = create_app({"TESTING": True, "WEBGUI_APPS_CONFIG": registry})
    return app.test_client(), registry


def start(browser, app, **inputs):
    response = browser.post(f"/api/v1/apps/{app}/run", json=inputs)
    assert response.status_code == 202, response.get_json()
    return f"/api/v1/apps/runs/{response.get_json()['id']}"


def wait(browser, url, status="completed"):
    deadline = time.monotonic() + 5
    while True:
        response = browser.get(url)
        assert response.status_code == 200
        data = response.get_json()
        if data["status"] == status:
            return data
        assert data["status"] not in ("failed", "completed", "cancelled"), data
        assert time.monotonic() < deadline, data
        time.sleep(0.01)


def test_catalog_lists_promoted_targets_and_defaults_to_generic(client):
    browser, _ = client
    response = browser.get("/api/v1/apps/")
    assert response.status_code == 200
    apps = response.get_json()["apps"]
    assert [(app["kind"], app["page"]) for app in apps] == [
        ("agent", "coding"),
        ("tool", "research"),
        ("flowchart", "generic"),
        ("tool", "story"),
        ("tool", "image"),
    ]


def test_duplicate_ids_are_reported(client):
    browser, registry = client
    registry.write_text(
        registry.read_text(encoding="utf-8") * 2, encoding="utf-8"
    )
    response = browser.get("/api/v1/apps/")
    assert response.status_code == 200
    assert len(response.json["apps"]) == 5
    assert "coding" in response.json["errors"][0]


def test_bad_page_does_not_hide_working_apps(client):
    browser, registry = client
    with registry.open("a", encoding="utf-8") as file:
        file.write("- {id: wrong, label: Wrong, kind: tool, target: unknown}\n")
    data = browser.get("/api/v1/apps/").json
    assert len(data["apps"]) == 5
    assert "wrong" in data["errors"][0]
    assert browser.post("/api/v1/apps/wrong/run", json={"prompt": "hi"}).status_code == 404


def test_story_passes_constraints_to_writer(client, monkeypatch):
    from theteam.api import apps

    def write(direction, constraints, progress):
        assert (direction, constraints) == ("Lost city", "No dialogue")
        return "Story draft"

    monkeypatch.setattr(apps, "write_story", write)
    browser, _ = client
    url = start(browser, "story", prompt="Lost city", constraints="No dialogue")
    assert wait(browser, url)["text"] == "Story draft"


def test_research_passes_question_to_orchestrator(client, monkeypatch):
    from theteam.api import apps

    def research(question, progress):
        assert question == "How do tides work?"
        return "Report with sources"

    monkeypatch.setattr(apps, "research_web", research)
    browser, _ = client
    url = start(browser, "research", prompt="How do tides work?")
    assert wait(browser, url)["text"] == "Report with sources"


def test_research_configuration_error_is_not_a_successful_report(client, monkeypatch, tmp_path):
    monkeypatch.setenv("PITHOS_CONFIG_DIR", str(tmp_path))
    url = start(client[0], "research", prompt="Tides")
    assert "domains" in wait(client[0], url, "failed")["error"]


def test_promoted_flowchart_runs_with_submitted_input(client, monkeypatch, tmp_path):
    configs = tmp_path / "flowcharts"
    configs.mkdir()
    (configs / "review.yaml").write_text(
        "name: review\n"
        "start_node: input\n"
        "nodes:\n"
        "  input: {type: chatinput, save_to: user_input}\n"
        "  output: {type: chatoutput, source: current_input, "
        "format_template: 'Reviewed: {current_input}'}\n"
        "edges:\n"
        "  - {from: input, to: output}\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("PITHOS_CONFIG_DIR", str(tmp_path))

    browser, _ = client
    url = start(browser, "review", prompt="Draft")
    assert "Reviewed: Draft" in wait(browser, url)["text"]


def test_shipped_reflection_uses_explicit_agent_and_original_input(client, monkeypatch):
    from pithos.agent import Agent

    monkeypatch.setenv("PITHOS_CONFIG_DIR", str(Path(__file__).parents[1] / "configs"))
    browser, registry = client
    entry = dict(id="review", label="Review", kind="flowchart", target="simple_reflect")
    registry.write_text(yaml.safe_dump([entry]), encoding="utf-8")
    send = Mock(side_effect=["first answer", "reflection", "final answer"])
    monkeypatch.setattr(Agent, "send", send)
    url = start(browser, "review", prompt="My question")
    assert "agent" in wait(browser, url, "failed")["error"]
    send.assert_not_called()
    registry.write_text(yaml.safe_dump([{**entry, "agent": "reviewer"}]), encoding="utf-8")
    url = start(browser, "review", prompt="My question")
    assert wait(browser, url)["text"] == "final answer"
    assert send.call_count == 3
    for text in ("My question", "first answer", "reflection"):
        assert text in send.call_args.args[0]


@pytest.mark.parametrize("cancel", [True, False])
def test_harness_waits_for_interactive_approval_and_can_cancel(
    client, tmp_path, monkeypatch, cancel
):
    from pithos.tools.coder.environment import WorkspaceEnvironment
    from pithos.tools.coder.harness import CodeHarness

    browser, _ = client
    monkeypatch.setenv("PITHOS_CONFIG_DIR", str(tmp_path))
    (tmp_path / "tools").mkdir()
    (tmp_path / "agents").mkdir()
    (tmp_path / "agents" / "code_harness.yaml").write_text("model: test\n")
    (tmp_path / "tools" / "code_config.yaml").write_text(yaml.safe_dump({
        "allowed_root": str(tmp_path), "allow_git": False, "write_trajectory": False,
    }))
    agent = Mock()
    agent.send.side_effect = [
        '```tool_call\n{"name":"run","arguments":{"command":"ls"}}\n```',
        '```tool_call\n{"name":"submit","arguments":{"summary":"Reviewed files"}}\n```',
    ]
    monkeypatch.setattr(CodeHarness, "_build_agent", lambda self: agent)
    execute = Mock(return_value="files")
    monkeypatch.setattr(WorkspaceEnvironment, "_exec", execute)
    monkeypatch.setattr(WorkspaceEnvironment, "get_diff", lambda self: "")
    url = start(browser, "coding", prompt="List files")
    pending = wait(browser, url, "waiting")["confirmation"]
    assert pending["command"] == "ls"
    assert browser.get(url).json["confirmation"] == pending
    execute.assert_not_called()
    if cancel:
        assert browser.post(url + "/cancel").status_code == 200
        wait(browser, url, "cancelled")
        execute.assert_not_called()
        assert agent.send.call_count == 1
    else:
        decision = {"request_id": pending["request_id"], "approved": True}
        assert browser.post(url + "/confirm", json=decision).status_code == 200
        assert browser.post(url + "/confirm", json=decision).status_code == 409
        assert "Reviewed files" in wait(browser, url)["text"]
        execute.assert_called_once()
        assert chat.chat_service.list_conversations()[0]["title"] == "Coding Harness"


@pytest.mark.parametrize("kind", ["agent", "flowchart"])
def test_promoted_agents_honor_nested_tools_and_confirmations(
    client, tmp_path, monkeypatch, kind
):
    from pithos.agent import Agent

    browser, registry = client
    monkeypatch.setenv("PITHOS_CONFIG_DIR", str(tmp_path))
    (tmp_path / "agents").mkdir()
    (tmp_path / "agents" / "review.yaml").write_text(
        "model: test\ntools: {enabled: true, auto_loop: true, max_iterations: 3}\n"
    )
    (tmp_path / "flowcharts").mkdir()
    (tmp_path / "flowcharts" / "review.yaml").write_text(
        "start_node: ask\nnodes:\n"
        "  ask: {type: agentprompt, agent: review, prompt: '{current_input}'}\nedges: []\n"
    )
    registry.write_text(f"- {{id: review, label: Review, kind: {kind}, target: review}}\n")

    def stream(self, message, *args, **kwargs):
        assert self.tools_enabled and self.tool_auto_loop
        assert self.tool_max_iterations == 3
        assert self.tool_executor.confirm_callback == self.tool_confirm_callback
        yield "approved" if self.tool_confirm_callback("inspect") else "denied"

    monkeypatch.setattr(Agent, "stream", stream)
    url = start(browser, "review", prompt="Read")
    request_id = wait(browser, url, "waiting")["confirmation"]["request_id"]
    assert browser.post(url + "/confirm", json={
        "request_id": request_id, "approved": "false",
    }).status_code == 400
    assert browser.post(url + "/confirm", json={
        "request_id": request_id, "approved": False,
    }).status_code == 200
    assert wait(browser, url)["text"] == "denied"


def test_flowchart_tool_node_respects_agent_allowlist_and_approval(
    client, tmp_path, monkeypatch
):
    from pithos.tools.cli_provider import CLIToolProvider
    from pithos.tools.models import ToolMetadata, ToolResult

    browser, registry = client
    monkeypatch.setenv("PITHOS_CONFIG_DIR", str(tmp_path))
    registry.write_text("- {id: check, label: Check, kind: flowchart, target: check, agent: reviewer}\n")
    for directory in ("tools", "agents", "flowcharts"):
        (tmp_path / directory).mkdir()
    (tmp_path / "tools" / "tool_config.yaml").write_text("mode: strict\nconfirm: [inspect]\n")
    (tmp_path / "agents" / "reviewer.yaml").write_text("model: test\ntools: [inspect]\n")
    flowchart = tmp_path / "flowcharts" / "check.yaml"
    flowchart.write_text(
        "start_node: inspect\nnodes:\n"
        "  inspect: {type: toolcall, command: '{current_input}', error_handling: stop}\n"
        "edges: []\n"
    )
    monkeypatch.setattr(CLIToolProvider, "discover", lambda self: {
        name: ToolMetadata(name, "", "test", "cross-platform", "manual")
        for name in ("inspect", "unlisted")
    })
    monkeypatch.setattr(CLIToolProvider, "can_execute", lambda self, name: True)
    execute = Mock(return_value=ToolResult(True, "verified", "", 0, 0, "inspect"))
    monkeypatch.setattr(CLIToolProvider, "execute", execute)
    url = start(browser, "check", prompt="unlisted")
    assert "not allowed" in wait(browser, url, "failed")["error"]
    url = start(browser, "check", prompt="inspect")
    pending = wait(browser, url, "waiting")["confirmation"]
    execute.assert_not_called()
    browser.post(url + "/confirm", json={
        "request_id": pending["request_id"], "approved": True,
    })
    assert "verified" in wait(browser, url)["text"]
    execute.assert_called_once()


def test_image_returns_only_the_generated_png(client, monkeypatch, tmp_path):
    from theteam.api import apps

    image = tmp_path / "generated.png"
    image.write_bytes(b"png content")
    unrelated = tmp_path / "private.png"
    unrelated.write_bytes(b"private")

    def generate(prompt: str) -> bytes:
        assert prompt == "A blue square"
        return image.read_bytes()

    monkeypatch.setattr(apps, "generate_image", generate)
    browser, _ = client
    url = start(browser, "image", prompt="A blue square", path=str(unrelated))
    assert wait(browser, url)["image"]
    response = browser.get(url + "/image")
    assert response.mimetype == "image/png"
    assert response.data == b"png content"
    response.close()
    assert browser.get("/api/v1/apps/image/private.png").status_code == 404


def test_image_generator_reloads_changed_settings(tmp_path, monkeypatch):
    from theteam.api import apps
    from pithos.tools.prompt2image.generator import Prompt2ImageGenerator

    monkeypatch.setenv("PITHOS_CONFIG_DIR", str(tmp_path))
    (tmp_path / "tools").mkdir()
    config = tmp_path / "tools" / "prompt2image_config.yaml"
    image = tmp_path / "image.png"

    def generate(self, prompt):
        image.write_text(str(self.config.width))
        return {"path": str(image)}

    monkeypatch.setattr(Prompt2ImageGenerator, "generate", generate)
    for width in (512, 768):
        config.write_text(f"enabled: true\nwidth: {width}\n")
        assert apps.generate_image("circle") == str(width).encode()


def test_blank_prompt_is_rejected(client):
    browser, _ = client
    response = browser.post("/api/v1/apps/story/run", json={"prompt": " "})
    assert response.status_code == 400
    assert "prompt" in response.get_json()["error"]
