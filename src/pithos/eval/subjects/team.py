"""Team subject — wraps :class:`~pithos.team.AgentTeam`.

Provide ``coordinator_model`` and a ``workers`` mapping from worker names
to model names or ``{model, provider}`` mappings. ``coordinator_provider``,
``max_rounds`` and ``completion_check`` are optional. A single worker's last
note is graded without its trailing status marker. Multi-worker teams retain
the formatted notes from ``AgentTeam.iterate``.
Programmatic ``instance`` injection also accepts teams with ``run`` or ``send``.
"""

from __future__ import annotations

import re
from copy import copy
from dataclasses import replace
from typing import Any, Optional

from ..models import RunContext, SubjectRun, TaskCase
from ..trace.ingest import build_eval_trace_from_agent
from .base import Subject


def _is_native_team(team: Any) -> bool:
    from pithos.team import AgentTeam

    return isinstance(team, AgentTeam) and hasattr(team, "workspaces")


class TeamSubject(Subject):
    """Multi-agent team subject under test."""

    def _build_team(self) -> Any:
        if self.config.get("instance") is not None:
            return self.config["instance"]

        from pithos.team import AgentTeam

        model = self.config.get("coordinator_model")
        workers = self.config.get("workers")
        if not model or not isinstance(workers, dict) or not workers:
            raise ValueError(
                f"TeamSubject {self.name!r}: provide a preconstructed team via "
                "'instance' or 'coordinator_model' and a non-empty 'workers' mapping"
            )
        team = AgentTeam(
            coordinator_model=model,
            coordinator_provider=self.config.get("coordinator_provider"),
        )
        for name, spec in workers.items():
            if isinstance(spec, str):
                team.add_agent(name, spec)
            elif isinstance(spec, dict) and spec.get("model"):
                team.add_agent(name, spec["model"], provider=spec.get("provider"))
            else:
                raise ValueError(f"Worker {name!r} requires a model")
        return team

    def _turn(self, team: Any, prompt: str) -> Any:
        if hasattr(team, "run"):
            return team.run(prompt)
        if hasattr(team, "send"):
            return team.send(prompt)
        if not hasattr(team, "iterate"):
            raise AttributeError("Team requires run(), send() or iterate()")
        # iterate() alone reuses an existing (possibly completed) task ledger.
        if hasattr(team, "set_team_task"):
            team.set_team_task(prompt)
        options = {
            key: self.config[key]
            for key in ("max_rounds", "completion_check")
            if key in self.config
        }
        result = team.iterate(prompt, **options)
        if _is_native_team(team) and len(team.worker_names()) == 1:
            ledger = team.workspaces[team.current_team_context].ledger
            if ledger and ledger.notes:
                return re.sub(
                    r"(?:^|\s)STATUS:\s*(?:DONE|IN_PROGRESS)\s*\Z",
                    "",
                    ledger.notes[-1].content,
                    flags=re.IGNORECASE,
                ).strip()
        return result

    def run(self, case: TaskCase, ctx: RunContext) -> SubjectRun:
        from pithos.metrics import MetricsCollector

        team = self._runtime(ctx, self._build_team)
        injected = self.config.get("instance") is not None
        if injected and ctx.extras.get("isolate_cases", True) and _is_native_team(team):
            # Keep the injected roster, but never mutate the caller's task or ledger.
            team = copy(team)
            team.workspaces = {
                name: replace(ws, started=False, ledger=None, team_task="")
                for name, ws in team.workspaces.items()
            }
        collector = MetricsCollector()
        agents = getattr(team, "agents", {})
        members = agents.values() if isinstance(agents, dict) else ()

        started = self._now()
        error: Optional[str] = None
        output = ""
        try:
            with self._prepare_agents(members, collector, ctx, injected=injected):
                for setup in case.setup_prompts:
                    self._turn(team, setup)
                output = str(self._turn(team, case.prompt))
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        ended = self._now()

        trace = build_eval_trace_from_agent(
            subject_name=self.name,
            case_id=case.case_id,
            collector=collector,
            started_at=started,
            ended_at=ended,
            output=output,
        )
        trace.completed = error is None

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
