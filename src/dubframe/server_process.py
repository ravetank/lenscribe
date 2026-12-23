"""Start a model server for one run, and stop it afterwards."""

from __future__ import annotations

import logging
import os
import shlex
import signal
import subprocess

from .engine import EngineError
from .folders import data_folder

log = logging.getLogger(__name__)

STOP_SECONDS = 5


class ServerProcess:
    def __init__(self, command: str):
        self.command = command
        self.log_path = data_folder() / "server.log"
        options: dict = {}
        if os.name == "nt":
            # Its own group, so Ctrl+C reaches Dubframe first and Dubframe stops the server.
            options["creationflags"] = (
                subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
            )
        else:
            options["start_new_session"] = True
        log.warning("Starting the model server. What it says goes to %s", self.log_path)
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("wb") as output:
                self.process = subprocess.Popen(
                    # Windows splits a command by its own rules, so it gets the text as it is.
                    command if os.name == "nt" else shlex.split(command),
                    stdin=subprocess.DEVNULL,
                    stdout=output,
                    stderr=subprocess.STDOUT,
                    **options,
                )
        except (OSError, ValueError) as exc:
            raise EngineError(f"The model server couldn't be started: {exc}") from exc

    def ended(self) -> bool:
        return self.process.poll() is not None

    def why_it_ended(self) -> str:
        lines = self.log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        last = " / ".join(line.strip() for line in lines[-3:] if line.strip()) or "nothing"
        return (
            f"The model server ended with code {self.process.returncode}. "
            f"The last it said was: {last}. All of it is in {self.log_path}"
        )

    def stop(self) -> None:
        """Stop the server and whatever it started, such as the program behind a script."""
        if self.ended():
            return
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/PID", str(self.process.pid), "/T", "/F"],
                capture_output=True,
                creationflags=subprocess.CREATE_NO_WINDOW,
                check=False,
            )
        else:
            self._signal(signal.SIGTERM)
        try:
            self.process.wait(STOP_SECONDS)
        except subprocess.TimeoutExpired:
            if os.name == "nt":
                self.process.kill()
            else:
                self._signal(signal.SIGKILL)
            self.process.wait()

    def _signal(self, number: int) -> None:
        try:
            os.killpg(self.process.pid, number)
        except ProcessLookupError:
            pass
