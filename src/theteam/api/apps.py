"""WebGUI app catalog and reconnectable execution endpoints."""

import logging
import re
from io import BytesIO
from pathlib import Path
from threading import Lock
from typing import Callable, Optional, TypedDict

import yaml
from flask import Blueprint, abort, current_app, jsonify, request, send_file

from pithos.config_manager import ConfigManager
from pithos.tools.prompt2image.generator import Prompt2ImageGenerator
from pithos.tools.prompt2image.provider import Prompt2ImageToolProvider
from theteam.api import API_PREFIX, chat
from theteam.services.app_agents import run_agent, run_coding, run_flowchart
from theteam.services.app_runs import AppRun, AppRuns, Result

logger = logging.getLogger(__name__)
bp = Blueprint("apps", __name__, url_prefix=f"{API_PREFIX}/apps")


class AppEntry(TypedDict):
    id: str
    label: str
    kind: str
    target: str
    page: str
    agent: str


_NAME = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_-]*")
_TOOL_PAGES = {
    "story": "craft-write",
    "research": "web-research",
    "image": "prompt2image",
}
_image_lock = Lock()
_generator: Optional[Prompt2ImageGenerator] = None


def _parse_entry(item: object, index: int) -> AppEntry:
    if not isinstance(item, dict):
        raise ValueError(f"App #{index} must be a mapping")
    app_id = item.get("id")
    label = item.get("label")
    kind = item.get("kind")
    target = item.get("target")
    page = item.get("page", "generic")
    agent = item.get("agent", "")
    if not isinstance(app_id, str) or not _NAME.fullmatch(app_id):
        raise ValueError(f"App #{index} has an invalid id")
    if not isinstance(label, str) or not label.strip():
        raise ValueError(f"App {app_id} needs a label")
    if not isinstance(target, str) or not _NAME.fullmatch(target):
        raise ValueError(f"App {app_id} has an invalid target")
    if "agent" in item and (
        kind != "flowchart" or not isinstance(agent, str) or not _NAME.fullmatch(agent)
    ):
        raise ValueError(f"App {app_id} has an invalid flowchart agent")
    if not isinstance(page, str) or not (
        (kind == "agent" and page in ("generic", "coding"))
        or (kind == "flowchart" and page == "generic")
        or (kind == "tool" and _TOOL_PAGES.get(page) == target)
    ):
        raise ValueError(f"App {app_id} has an unsupported kind, page, or target")
    return AppEntry(
        id=app_id, label=label.strip(), kind=kind, target=target, page=page, agent=agent
    )


def load_catalog(path: Path) -> tuple[dict[str, AppEntry], list[str]]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("Expected a YAML list of apps (use [] for an empty list)")
    catalog: dict[str, AppEntry] = {}
    errors: list[str] = []
    for index, item in enumerate(data, 1):
        try:
            entry = _parse_entry(item, index)
            if entry["id"] in catalog:
                raise ValueError(f"Duplicate app id: {entry['id']}")
            catalog[entry["id"]] = entry
        except ValueError as exc:
            errors.append(str(exc))
    return catalog, errors


def _catalog() -> tuple[dict[str, AppEntry], list[str]]:
    path = current_app.config.get("WEBGUI_APPS_CONFIG")
    if path is None:
        path = ConfigManager().config_dir / "apps.yaml"
    return load_catalog(Path(path))


@bp.errorhandler(ValueError)
@bp.errorhandler(OSError)
@bp.errorhandler(yaml.YAMLError)
def config_error(error):
    logger.error("WebGUI app configuration error: %s", error)
    return jsonify(error=f"WebGUI app configuration error: {error}"), 500


@bp.get("/")
def list_apps():
    catalog, errors = _catalog()
    return jsonify(apps=list(catalog.values()), errors=errors)


def write_story(direction: str, constraints: str, progress: Callable[[str], None]) -> str:
    from pithos.tools.craft_writer.writer import CraftWriter

    if constraints:
        direction = f"{direction}\n\nConstraints:\n{constraints}"
    writer = CraftWriter(ConfigManager(), on_progress=progress)
    if not writer.config.enabled:
        raise ValueError("Story writing is disabled in craft_writing_config.yaml")
    story = writer.write(direction)
    if not story.full_text.strip() and not any(s.text.strip() for s in story.sections):
        raise RuntimeError("; ".join(story.errors) or "No story was produced")
    return story.to_markdown()


def research_web(question: str, progress: Callable[[str], None]) -> str:
    from pithos.tools.web_researcher.researcher import WebResearcher

    researcher = WebResearcher(ConfigManager(), on_progress=progress)
    if not researcher.config.enabled:
        raise ValueError("Research is disabled in web_research_config.yaml")
    report = researcher.research(question)
    if not report.summary.strip() or not (report.excerpts or report.sources):
        raise RuntimeError("; ".join(report.errors) or "No research summary was produced")
    return report.to_markdown()


def generate_image(prompt: str) -> bytes:
    global _generator
    provider = Prompt2ImageToolProvider(ConfigManager())
    if not provider.config.enabled:
        raise ValueError("Image generation is disabled in prompt2image_config.yaml")
    if _generator is None or _generator.config != provider.config:
        _generator = provider.generator
    path = _generator.generate(prompt)["path"]
    return Path(path).read_bytes()


def _execute(entry: AppEntry, prompt: str, constraints: str, run: AppRun) -> Result:
    target = entry["target"]
    if entry["kind"] == "agent":
        runner = run_coding if entry["page"] == "coding" else run_agent
        text = runner(target, prompt, run)
        run.progress("Saving conversation")
        if not text.strip():
            raise ValueError("The agent returned an empty response")
        chat.chat_service.create_conversation(target, entry["label"], exchange=(prompt, text))
        return text
    if entry["kind"] == "flowchart":
        return run_flowchart(target, prompt, entry["agent"], run)
    if entry["page"] == "story":
        return write_story(prompt, constraints, run.progress)
    if entry["page"] == "research":
        return research_web(prompt, run.progress)
    run.progress("Waiting for image generator")
    with _image_lock:
        run.progress("Generating image")
        return generate_image(prompt)


def _runs() -> AppRuns:
    return current_app.extensions["app_runs"]


def _run(run_id: str) -> AppRun:
    run = _runs().get(run_id)
    if run is None:
        abort(404)
    return run


@bp.post("/<app_id>/run")
def run_app(app_id: str):
    catalog, _ = _catalog()
    entry = catalog.get(app_id)
    if entry is None:
        return jsonify(error="App not found"), 404
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify(error="Expected a JSON object"), 400
    prompt = data.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        return jsonify(error="A non-empty prompt is required"), 400
    constraints = data.get("constraints", "")
    if not isinstance(constraints, str):
        return jsonify(error="Constraints must be text"), 400
    try:
        run = _runs().start(
            app_id, lambda job: _execute(entry, prompt.strip(), constraints.strip(), job)
        )
    except RuntimeError as exc:
        return jsonify(error=str(exc)), 503
    return jsonify(run.snapshot()), 202


@bp.get("/runs/<run_id>")
def run_status(run_id: str):
    return jsonify(_run(run_id).snapshot())


@bp.get("/runs/<run_id>/image")
def run_image(run_id: str):
    image = _run(run_id).image
    if image is None:
        abort(404)
    return send_file(BytesIO(image), mimetype="image/png")


@bp.post("/runs/<run_id>/cancel")
def cancel_run(run_id: str):
    run = _run(run_id)
    run.cancel()
    return jsonify(run.snapshot())


@bp.post("/runs/<run_id>/confirm")
def confirm_run(run_id: str):
    run = _run(run_id)
    data = request.get_json(silent=True)
    if not isinstance(data, dict) or not isinstance(data.get("approved"), bool):
        return jsonify(error="Expected an approval decision"), 400
    if not run.answer(data.get("request_id", ""), data["approved"]):
        return jsonify(error="This approval is no longer pending"), 409
    return jsonify(run.snapshot())
