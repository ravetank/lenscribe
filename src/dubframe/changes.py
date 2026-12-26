"""Rename, copy and undo. Every change to the user's files happens here."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from shutil import copy2

from .proposals import Proposal, read_csv

log = logging.getLogger(__name__)


def execute_renames(
    proposals: list[Proposal],
    rename_log_path: Path,
    copy_mode: bool = False,
    output_dir: Path | None = None,
) -> tuple[int, int]:
    """Apply renames (or copies) and write an undo log.

    Returns (success_count, skip_count).
    """
    undo_log: list[dict[str, str]] = []
    success = 0
    skipped = 0

    for p in proposals:
        if p.status != "ready":
            skipped += 1
            continue

        source = p.source_path

        if copy_mode:
            assert output_dir is not None
            target = output_dir / p.new_name
        else:
            target = source.with_name(p.new_name)

        if target.exists():
            log.warning("Target exists, skipping: %s", target)
            skipped += 1
            continue

        try:
            if copy_mode:
                output_dir.mkdir(parents=True, exist_ok=True)
                copy2(source, target)
                log.debug("Copied: %s -> %s", source.name, target)
            else:
                source.rename(target)
                log.debug("Renamed: %s -> %s", source.name, target.name)

            undo_log.append(
                {
                    "original": str(source),
                    "renamed": str(target),
                    "mode": "copy" if copy_mode else "rename",
                }
            )
            success += 1

        except OSError as exc:
            log.error("Failed to %s %s: %s", "copy" if copy_mode else "rename", source, exc)
            skipped += 1

    # Write undo log (append if it already exists)
    existing_log: list = []
    if rename_log_path.exists():
        try:
            existing_log = json.loads(rename_log_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            pass

    existing_log.extend(undo_log)
    rename_log_path.write_text(
        json.dumps(existing_log, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    log.info("Undo log updated: %s (%d entries)", rename_log_path, len(existing_log))

    return success, skipped


def execute_from_csv(
    csv_path: Path,
    rename_log_path: Path,
    copy_mode: bool = False,
    output_dir: Path | None = None,
) -> tuple[int, int]:
    """Apply renames from an edited CSV file."""
    pairs = read_csv(csv_path)
    proposals = [
        Proposal(
            source=str(src),
            caption="",
            stem="",
            width=0,
            height=0,
            size_bytes=0,
            new_name=name,
            status="ready",
        )
        for src, name in pairs
    ]
    return execute_renames(proposals, rename_log_path, copy_mode, output_dir)


def undo_renames(log_path: Path) -> tuple[int, int]:
    """Reverse renames using the undo log. Processes in reverse order."""
    if not log_path.exists():
        log.error("Undo log not found: %s", log_path)
        return 0, 0

    entries = json.loads(log_path.read_text(encoding="utf-8"))
    restored = 0
    failed = 0

    # Process in reverse order to handle any sequential dependencies
    for entry in reversed(entries):
        original = Path(entry["original"])
        renamed = Path(entry["renamed"])
        mode = entry.get("mode", "rename")

        if not renamed.exists():
            log.warning("Renamed file not found, skipping: %s", renamed)
            failed += 1
            continue

        if original.exists():
            log.warning("Original path already occupied, skipping: %s", original)
            failed += 1
            continue

        try:
            if mode == "copy":
                renamed.unlink()
                log.debug("Deleted copy: %s", renamed)
            else:
                renamed.rename(original)
                log.debug("Restored: %s -> %s", renamed.name, original.name)
            restored += 1
        except OSError as exc:
            log.error("Failed to undo %s: %s", renamed, exc)
            failed += 1

    # Clear the undo log after successful reversal
    if failed == 0:
        log_path.unlink(missing_ok=True)
        log.info("Undo complete, log cleared")
    else:
        log.warning("Undo finished with %d failures — log preserved", failed)

    return restored, failed
