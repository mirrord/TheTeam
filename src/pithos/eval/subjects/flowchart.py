"""Flowchart subject — wraps a :class:`~pithos.flowchart.Flowchart`.

Config keys:

* ``flowchart`` — registered flowchart config name.
* ``agents`` — mapping of agent name -> registered agent config name,
  or list of registered agent names (used as both alias + config name).
* ``instance`` *(optional, programmatic)* — preconstructed Flowchart.
* ``agents_instance`` *(optional, programmatic)* — dict[name, Agent]
  passed straight through to ``Flowchart.run``.
* ``max_steps`` *(optional, default 100)* — passed to ``Flowchart.run``.
"""

from __future__ import annotations

from typing import Any, Optional

from ..models import RunContext, SubjectRun, TaskCase
from ..trace.ingest import build_eval_trace_from_flowchart
from .base import Subject


class FlowchartSubject(Subject):
    """Flowchart-based subject under test."""

    def _build_flowchart(self) -> Any:
        if "instance" in self.config and self.config["instance"] is not None:
            return self.config["instance"]

        from pithos import ConfigManager, Flowchart

        cm = self.config.get("config_manager") or ConfigManager()
        flow_name = self.config.get("flowchart")
        if not flow_name:
            raise ValueError(
                f"FlowchartSubject {self.name!r}: 'flowchart' config key required"
            )
        return Flowchart.from_registered(flow_name, cm)

    def _build_agents(self) -> dict[str, Any]:
        if (
            "agents_instance" in self.config
            and self.config["agents_instance"] is not None
        ):
            return dict(self.config["agents_instance"])

        from pithos import ConfigManager
        from pithos.agent import Agent

        cm = self.config.get("config_manager") or ConfigManager()
        raw = self.config.get("agents", {})
        agents: dict[str, Any] = {}
        if isinstance(raw, list):
            for alias in raw:
                agents[alias] = Agent.from_config(alias, cm)
        elif isinstance(raw, dict):
            for alias, registered_name in raw.items():
                agents[alias] = Agent.from_config(registered_name or alias, cm)
        return agents

    def run(self, case: TaskCase, ctx: RunContext) -> SubjectRun:
        from pithos.metrics import MetricsCollector

        flowchart, agents = self._runtime(
            ctx, lambda: (self._build_flowchart(), self._build_agents())
        )

        collector = MetricsCollector()
        flowchart.attach_metrics(collector, name=self.name)

        if hasattr(flowchart, "enable_trace"):
            flowchart.enable_trace()

        started = self._now()
        error: Optional[str] = None
        output = ""
        runtime_trace = None
        try:
            max_steps = int(self.config.get("max_steps", 100))
            with self._prepare_agents(
                agents.values(),
                collector,
                ctx,
                injected=self.config.get("agents_instance") is not None,
            ):
                for prompt in [*case.setup_prompts, case.prompt]:
                    flowchart.reset()
                    try:
                        output = flowchart.run(
                            agents=agents, initial_input=prompt, max_steps=max_steps
                        )
                    finally:
                        if hasattr(flowchart, "get_execution_trace"):
                            runtime_trace = flowchart.get_execution_trace()
                    # run() returns the last message even when the graph is unfinished.
                    finished = getattr(flowchart, "finished", None)
                    if getattr(runtime_trace, "completed", finished) is False:
                        raise RuntimeError(
                            f"Flowchart did not complete within max_steps={max_steps}"
                        )
        except Exception as exc:
            output = ""
            error = f"{type(exc).__name__}: {exc}"
        ended = self._now()

        trace = build_eval_trace_from_flowchart(
            subject_name=self.name,
            case_id=case.case_id,
            collector=collector,
            runtime_trace=runtime_trace,
            started_at=started,
            ended_at=ended,
        )
        if error:
            trace.completed = False

        return SubjectRun(
            subject_name=self.name,
            case_id=case.case_id,
            output=output,
            metrics=collector,
            trace=trace,
            started_at=started,
            ended_at=ended,
            error=error,
        )
