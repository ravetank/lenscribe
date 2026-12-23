"""Finished captions, saved so an interrupted run can carry on."""

from __future__ import annotations

import json
import logging
from pathlib import Path

log = logging.getLogger(__name__)


def load_checkpoint(path: Path) -> dict[str, str]:
    """Load caption checkpoint: {absolute_image_path: raw_caption}."""
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            log.info("Loaded checkpoint with %d cached captions", len(data))
            return data
        except (json.JSONDecodeError, OSError) as exc:
            log.warning("Corrupt checkpoint, starting fresh: %s", exc)
    return {}


def save_checkpoint(path: Path, data: dict[str, str]) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)  # atomic on POSIX, near-atomic on NTFS
