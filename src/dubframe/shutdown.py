"""Ctrl+C asks the current run to stop after the photo it is on."""

from __future__ import annotations

import logging
import sys

log = logging.getLogger(__name__)

requested = False


def handle_signal(signum, frame):
    global requested
    if requested:
        # Second Ctrl+C: hard exit
        sys.exit(130)
    requested = True
    log.warning("Shutdown requested — finishing current image, then saving progress...")
