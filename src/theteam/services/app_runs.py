"""Process-local WebGUI jobs. A browser can reattach using its run ID."""

import logging
from concurrent.futures import CancelledError
from threading import Condition, Lock, Thread
from typing import Callable, Optional, Union
from uuid import uuid4

logger = logging.getLogger(__name__)
Result = Union[str, bytes]
_FINISHED = {"completed", "failed", "cancelled"}
_MAX_ACTIVE = 8
_MAX_RETAINED = 32


class AppRun:
    """One worker's output, cancellation flag and pending approval."""

    def __init__(self, app_id: str):
        self.id = uuid4().hex
        self.app_id = app_id
        self._condition = Condition()
        self._status = "running"
        self._progress = "Starting"
        self._text = ""
        self._error: Optional[str] = None
        self._image: Optional[bytes] = None
        self._confirmation: Optional[dict[str, str]] = None
        self._answer: Optional[bool] = None

    def snapshot(self) -> dict:
        with self._condition:
            return {
                "id": self.id,
                "app_id": self.app_id,
                "status": self._status,
                "progress": self._progress,
                "text": self._text,
                "image": self._image is not None,
                "error": self._error,
                "confirmation": self._confirmation,
            }

    @property
    def image(self) -> Optional[bytes]:
        with self._condition:
            return self._image

    def progress(self, detail: str, chunk: str = "") -> None:
        with self._condition:
            if self._status == "cancelling":
                raise CancelledError()
            self._progress = detail
            self._text += chunk

    def cancel(self) -> None:
        with self._condition:
            if self._status not in _FINISHED:
                self._status = "cancelling"
                self._confirmation = None
                self._condition.notify_all()

    def confirm(self, command: str) -> bool:
        # Called inside the tool's confirmation lock. Never wait on the
        # Socket.IO connection: the browser may reload during the prompt.
        with self._condition:
            if self._status == "cancelling":
                return False
            self._status = "waiting"
            self._confirmation = {"request_id": uuid4().hex, "command": command}
            self._answer = None
            self._condition.wait_for(lambda: self._confirmation is None, timeout=30)
            self._confirmation = None
            if self._status == "cancelling":
                return False
            self._status = "running"
            return self._answer is True

    def answer(self, request_id: str, approved: bool) -> bool:
        with self._condition:
            if not self._confirmation or self._confirmation["request_id"] != request_id:
                return False
            self._answer = approved
            self._confirmation = None
            self._condition.notify_all()
            return True

    def execute(self, worker: Callable[["AppRun"], Result]) -> None:
        try:
            self.progress("Running")
            result = worker(self)
            if not result:
                raise ValueError("The app produced no output")
            with self._condition:
                if self._status == "cancelling":
                    raise CancelledError()
                if isinstance(result, bytes):
                    self._image = result
                else:
                    self._text = result
                self._status = "completed"
        except CancelledError:
            with self._condition:
                self._status = "cancelled"
        except Exception as exc:
            # Worker exceptions cannot propagate to the already-finished POST.
            logger.exception("App %s run %s failed", self.app_id, self.id)
            with self._condition:
                self._status = "failed"
                self._error = str(exc) or type(exc).__name__


class AppRuns:
    """Bound active workers and retained outputs, never evicting a live run."""

    def __init__(self):
        self._lock = Lock()
        self._runs: dict[str, AppRun] = {}

    def get(self, run_id: str) -> Optional[AppRun]:
        with self._lock:
            return self._runs.get(run_id)

    def start(self, app_id: str, worker: Callable[[AppRun], Result]) -> AppRun:
        with self._lock:
            finished = [
                key for key, run in self._runs.items()
                if run.snapshot()["status"] in _FINISHED
            ]
            if len(self._runs) - len(finished) >= _MAX_ACTIVE:
                raise RuntimeError("Too many active app runs; wait for one to finish")
            for key in finished[:-_MAX_RETAINED]:
                del self._runs[key]
            run = AppRun(app_id)
            Thread(target=run.execute, args=(worker,), daemon=True).start()
            self._runs[run.id] = run
            return run
