"""Ctrl+C, or Stop in the window, asks the current run to stop after the photo it is on."""

from __future__ import annotations

import logging
import os
import sys
from threading import Thread

log = logging.getLogger(__name__)

# Set by the window for the commands it starts.
WATCH_INPUT = "DUBFRAME_STOP_WHEN_INPUT_ENDS"

requested = False


def request() -> None:
    global requested
    if not requested:
        requested = True
        log.warning("Stopping. What is finished is kept.")


def handle_signal(signum, frame):
    if requested:
        # Second Ctrl+C: hard exit
        sys.exit(130)
    request()


def watch_input() -> None:
    """Stop when standard input ends.

    Windows can't send Ctrl+C to a command that has no console, so the window holds the other end
    of a pipe and lets go of it. If the window itself dies, the run stops as well.
    """
    if os.environ.pop(WATCH_INPUT, None):
        Thread(target=_wait_for_end_of_input, daemon=True).start()


def _wait_for_end_of_input() -> None:
    # os.read, because a thread waiting in sys.stdin can crash Python as it exits.
    try:
        while os.read(0, 1024):
            pass
    except OSError:
        pass
    request()
