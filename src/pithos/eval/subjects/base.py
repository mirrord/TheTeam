"""Base Subject ABC and the dispatcher that builds subjects from specs."""

from __future__ import annotations

from abc import ABC, abstractmethod
from contextlib import ExitStack, contextmanager
from datetime import datetime
from typing import Any, Callable, Iterable, Iterator, Optional

from ..config import SubjectSpec
from ..models import RunContext, SubjectRun, TaskCase


class Subject(ABC):
    """Abstract base for evaluatable subjects.

    Concrete subjects (agent, flowchart, team) are responsible for
    wiring up metrics + tracing around the underlying runtime call so
    callers only see a uniform :class:`SubjectRun`.
    """

    def __init__(self, name: str, config: Optional[dict] = None) -> None:
        self.name = name
        self.config = dict(config or {})
        self._shared_runtime: Any = None

    @abstractmethod
    def run(self, case: TaskCase, ctx: RunContext) -> SubjectRun:
        """Execute *case* against the subject and return the result."""

    # ------------------------------------------------------------------
    # Convenience helpers used by concrete subjects
    # ------------------------------------------------------------------

    @staticmethod
    def _now() -> datetime:
        return datetime.now()

    def _runtime(self, ctx: RunContext, build: Callable[[], Any]) -> Any:
        """Keep isolated attempts local, even if an earlier attempt is still running."""
        if ctx.extras.get("isolate_cases", True):
            return build()
        if self._shared_runtime is None:
            self._shared_runtime = build()
        return self._shared_runtime

    @contextmanager
    def _prepare_agents(
        self,
        agents: Iterable[Any],
        collector: Any,
        ctx: RunContext,
        *,
        injected: bool,
    ) -> Iterator[None]:
        """Scope agent histories, metrics and generation limits to one attempt."""
        from pithos.agent import Agent, AgentContext

        timeout = ctx.extras.get("timeout")
        isolate = ctx.extras.get("isolate_cases", True)
        collector.enable_tool_trace()
        with ExitStack() as restore:

            def override(agent: Any, attr: str, value: Any) -> None:
                restore.callback(setattr, agent, attr, getattr(agent, attr))
                setattr(agent, attr, value)

            for agent in agents:
                if isinstance(agent, Agent) and hasattr(agent, "contexts"):
                    if isolate and not injected:
                        restore.callback(agent.close)
                    restore.callback(setattr, agent, "metrics", agent.metrics)
                    override(agent, "raise_on_generation_timeout", True)
                    if isolate and injected:
                        # Keep named contexts and prompts, but leave the caller's
                        # conversation and persistent history untouched.
                        restore.callback(
                            setattr, agent, "current_context", agent.current_context
                        )
                        contexts = {
                            name: AgentContext(name, old.system_prompt["content"])
                            for name, old in agent.contexts.items()
                        }
                        override(agent, "contexts", contexts)
                        override(agent, "history_store", None)
                elif isolate and injected:
                    clear = getattr(agent, "clear_context", None)
                    if callable(clear):
                        clear()

                if callable(getattr(agent, "attach_metrics", None)):
                    agent.attach_metrics(collector)
                if timeout and timeout > 0 and hasattr(agent, "generation_timeout"):
                    previous = agent.generation_timeout
                    cap = timeout
                    if isinstance(previous, (int, float)):
                        cap = min(previous, timeout)
                    override(agent, "generation_timeout", cap)
            yield


SubjectFactory = Callable[[SubjectSpec], Subject]


_REGISTRY: dict[str, SubjectFactory] = {}


def register_subject_type(type_name: str, factory: SubjectFactory) -> None:
    """Register a :class:`Subject` factory under *type_name*."""
    _REGISTRY[type_name] = factory


def build_subject(spec: SubjectSpec) -> Subject:
    """Construct a :class:`Subject` from a :class:`SubjectSpec`.

    Falls back to importing the concrete subject classes lazily so
    importing :mod:`pithos.eval.subjects` does not force flowchart /
    team modules to load if they are not needed.
    """
    if spec.type not in _REGISTRY:
        # Lazy registration of built-ins on first call.
        from .agent import AgentSubject
        from .flowchart import FlowchartSubject
        from .team import TeamSubject

        _REGISTRY.setdefault("agent", lambda s: AgentSubject(s.name, s.config))
        _REGISTRY.setdefault("flowchart", lambda s: FlowchartSubject(s.name, s.config))
        _REGISTRY.setdefault("team", lambda s: TeamSubject(s.name, s.config))

    if spec.type not in _REGISTRY:
        raise ValueError(f"Unknown subject type: {spec.type!r}")
    return _REGISTRY[spec.type](spec)
