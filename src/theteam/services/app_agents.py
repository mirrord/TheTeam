"""Run promoted agents, coding tasks and flowcharts with WebGUI approvals."""

from contextlib import ExitStack

from pithos.agent import Agent
from pithos.config_manager import ConfigManager
from pithos.flowchart import Flowchart
from pithos.flownode import (
    AgentPromptNode, GetHistoryNode, PromptNode, SetHistoryNode, ToolCallNode,
)
from pithos.tools.coder.harness import CodeHarness
from pithos.tools.coder.models import CodeHarnessConfig
from theteam.services.agent_service import configure_agent_tools
from theteam.services.app_runs import AppRun


def _agent(cm: ConfigManager, name: str, run: AppRun, stack: ExitStack) -> Agent:
    config = cm.get_config(name, "agents")
    if not config:
        raise ValueError(f"Agent configuration not found: {name}")
    agent = Agent.from_dict(config, cm)
    stack.callback(agent.close)
    agent.set_tool_confirm_callback(run.confirm)
    configure_agent_tools(agent, config, cm)
    return agent


def run_agent(target: str, prompt: str, run: AppRun) -> str:
    with ExitStack() as stack:
        agent = _agent(ConfigManager(), target, run, stack)
        chunks = []
        for chunk in agent.stream(prompt):
            run.progress("Generating", chunk)
            chunks.append(chunk)
        return "".join(chunks)


def run_coding(target: str, prompt: str, run: AppRun) -> str:
    cm = ConfigManager()
    config = CodeHarnessConfig.from_dict(cm.get_config("code_config", "tools"))
    if not config.enabled:
        raise ValueError("Coding harness is disabled in code_config.yaml")
    if not cm.get_config(target, "agents"):
        raise ValueError(f"Coding agent configuration not found: {target}")
    config.subagent_config_name = target
    harness = CodeHarness(
        cm, config=config, confirm_callback=run.confirm, on_progress=run.progress
    )
    result = harness.run(prompt)
    if not result.success:
        raise RuntimeError(result.to_summary())
    return result.to_markdown()


def run_flowchart(target: str, prompt: str, default_agent: str, run: AppRun) -> str:
    cm = ConfigManager()
    flowchart = Flowchart.from_registered(target, cm)
    context = flowchart.message_router.shared_context
    context["config_manager"] = cm
    with ExitStack() as stack:
        agents: dict[str, Agent] = {}
        for _, data in flowchart.graph.nodes(data=True):
            node = data["nodeobj"]
            if isinstance(node, (PromptNode, ToolCallNode)):
                if not default_agent:
                    raise ValueError(f"Flowchart {target} needs an 'agent' in apps.yaml")
                name = default_agent
            elif isinstance(node, (AgentPromptNode, GetHistoryNode, SetHistoryNode)):
                name = node.agent
            else:
                continue
            if name not in agents:
                agents[name] = _agent(cm, name, run, stack)
            if isinstance(node, (PromptNode, ToolCallNode)):
                context["agent"] = agents[name]
            if isinstance(node, ToolCallNode):
                if not agents[name].tools_enabled:
                    raise ValueError(f"Flowchart {target} needs tools enabled on agent {name}")
                context["tool_executor"] = agents[name].tool_executor
                context["tool_registry"] = agents[name].tool_registry
        output = flowchart.run(
            agents=agents,
            initial_input=prompt,
            on_progress=lambda event: run.progress(f"Running {event.node_id}"),
        )
        if not flowchart.finished:
            raise RuntimeError("Flowchart stopped at the step limit")
        return output
