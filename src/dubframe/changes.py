"""Rename, copy and undo. Every change to the user's photos happens here."""

from __future__ import annotations

import filecmp
import logging
import os
import stat
from pathlib import Path
from shutil import copyfileobj, copystat

from . import shutdown
from .journal import Change, Journal, JournalError
from .proposals import Proposal, read_csv

log = logging.getLogger(__name__)


def execute_renames(
    proposals: list[Proposal],
    rename_log_path: Path,
    copy_mode: bool = False,
    output_dir: Path | None = None,
    settings: dict | None = None,
) -> tuple[int, int]:
    """Apply renames (or copies), writing them to the journal first.

    Returns (success_count, skip_count).
    """
    kind = "copy" if copy_mode else "rename"
    plan: list[Change] = []
    for p in proposals:
        if p.status != "ready":
            continue
        source = p.source_path.absolute()
        if copy_mode:
            assert output_dir is not None
            target = output_dir.absolute() / p.new_name
        else:
            target = source.with_name(p.new_name)
        change = Change(kind, source, target)
        change.remember_file()
        if copy_mode and target.exists():
            # Said now, so that after a crash this older file isn't taken for a new copy.
            change.state, change.note = "skipped", f"{target} already exists"
        plan.append(change)
    left_alone = len(proposals) - len(plan)
    if not plan:
        return 0, left_alone

    success = 0
    with Journal(rename_log_path, create=True) as journal:
        settle(journal)
        run = journal.start_run(kind, plan, left_alone=left_alone, settings=settings)
        for change in plan:
            if change.state == "skipped":
                log.warning("Skipping %s: %s", change.source, change.note)
                continue
            if shutdown.requested:
                journal.mark(change, "skipped", "stopped before this photo")
                continue
            problem = apply_change(change)
            if problem:
                log.warning("Skipping %s: %s", change.source, problem)
                journal.mark(change, "skipped", problem)
            else:
                journal.mark(change, "done")
                success += 1
        journal.set_state(run, "stopped" if shutdown.requested else "applied", finished=True)
        journal.export()

    return success, left_alone + len(plan) - success


def apply_change(change: Change) -> str:
    """Rename or copy one photo. Returns what went wrong, or an empty string."""
    if change.target.exists():
        return f"{change.target} already exists"
    try:
        if change.kind == "copy":
            copy_photo(change.source, change.target)
            log.debug("Copied: %s -> %s", change.source.name, change.target)
        else:
            change.source.rename(change.target)
            log.debug("Renamed: %s -> %s", change.source.name, change.target.name)
    except OSError as exc:
        return f"couldn't {change.kind} it: {exc}"
    return ""


def partial_copy(target: Path) -> Path:
    return target.with_name(f".{target.name[:200]}.dubframe-part")


def copy_photo(source: Path, target: Path) -> None:
    """Copy under a temporary name first, so a crash never leaves half a photo that looks whole."""
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = partial_copy(target)
    try:
        with source.open("rb") as original, partial.open("wb") as copy:
            copyfileobj(original, copy, 1024 * 1024)
            copy.flush()
            os.fsync(copy.fileno())
        copystat(source, partial)
        partial.rename(target)
    except OSError:
        delete(partial)
        raise


def delete(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except PermissionError:
        # Windows won't delete a read-only file, and a copy of one is read-only too.
        path.chmod(stat.S_IWRITE)
        path.unlink()


def settle(journal: Journal) -> None:
    """Finish the books on a run that was cut off, by looking at where the photos are."""
    for run in journal.runs():
        if run["state"] == "applying":
            planned = journal.changes(run["id"], "planned")
            for change in planned:
                if change.kind == "copy":
                    delete(partial_copy(change.target))
                happened = is_applied(change)
                journal.mark(
                    change, "done" if happened else "skipped", "" if happened else "cut off"
                )
            journal.set_state(run["id"], "stopped", finished=True)
            log.warning(
                "An earlier run was cut off. %d of its %d photos had been changed, and undo can "
                "put those back.",
                len(journal.changes(run["id"], "done")),
                len(journal.changes(run["id"])),
            )
        elif run["state"] == "undoing":
            for change in journal.changes(run["id"], "done"):
                if is_undone(change):
                    journal.mark(change, "undone")
            close_undo(journal, run["id"])
    journal.export()


def is_applied(change: Change) -> bool:
    if change.kind == "copy":
        # A copy gets its final name only once it is complete.
        return same_contents(change.source, change.target)
    return find_renamed(change) == change.target


def is_undone(change: Change) -> bool:
    if change.kind == "copy":
        return not change.target.exists()
    return find_renamed(change) == change.source


def find_renamed(change: Change) -> Path | None:
    """Which of its two names a renamed photo has now, or None when that can't be told.

    Looking for the photo itself comes first, because in a chain of renames another photo can
    have either name.
    """
    names = (change.target, change.source)
    for strict in (True, False):
        for path in names:
            if change.is_at(path, strict=strict):
                return path
    present = [path for path in names if path.exists()]
    return present[0] if len(present) == 1 else None


def same_contents(first: Path, second: Path) -> bool:
    try:
        return filecmp.cmp(first, second, shallow=False)
    except OSError:
        return False


def execute_from_csv(
    csv_path: Path,
    rename_log_path: Path,
    copy_mode: bool = False,
    output_dir: Path | None = None,
    settings: dict | None = None,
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
    return execute_renames(proposals, rename_log_path, copy_mode, output_dir, settings)


def undo_run(log_path: Path, number: int | None = None) -> tuple[int, int]:
    """Undo the latest run in the log, or the given one, last change first.

    Returns (restored_count, failed_count).
    """
    with Journal(log_path, create=False) as journal:
        settle(journal)
        if number is None:
            run = journal.latest_to_undo()
            if run is None:
                print("Nothing left to undo.")
                return 0, 0
        else:
            run = next((row for row in journal.runs() if row["id"] == number), None)
            if run is None:
                raise JournalError(f"There is no run {number} in {journal.record_path}")

        restored = failed = 0
        done = journal.changes(run["id"], "done")
        print(f"Undoing run {run['id']} ({run['kind']}, started {run['started']})")
        journal.set_state(run["id"], "undoing")
        for change in reversed(done):
            if shutdown.requested:
                break
            problem = undo_change(change)
            if problem:
                log.warning("Can't undo %s: %s", change.target, problem)
                journal.mark(change, "done", problem)
                failed += 1
            else:
                journal.mark(change, "undone")
                restored += 1
        close_undo(journal, run["id"])
        journal.export()

        earlier = journal.latest_to_undo(before=run["id"])
        if shutdown.requested:
            print("Stopped. Undo again to finish this run.")
        elif failed:
            print("Fix what the warnings name, then undo again to finish this run.")
            if earlier:
                print(f"To skip it and undo the run before, use --undo-run {earlier['id']}.")
        elif earlier:
            print(f"Undo again to undo run {earlier['id']}, started {earlier['started']}.")
    return restored, failed


def close_undo(journal: Journal, run: int) -> None:
    left = journal.changes(run, "done")
    journal.set_state(run, "partly undone" if left else "undone")


def undo_change(change: Change) -> str:
    """Put one photo back. Returns what went wrong, or an empty string."""
    source, target = change.source, change.target
    try:
        if change.kind == "copy":
            if not target.exists():
                return ""
            # Deleting is only safe while the same picture is still in the original.
            if not source.exists():
                return f"the copy was kept, because its original {source} is gone"
            if not same_contents(source, target):
                return "the copy was kept, because it no longer matches its original"
            delete(target)
            log.debug("Deleted copy: %s", target)
        elif not target.exists():
            if find_renamed(change) != source or change.is_someone_else(source):
                return "that file is gone"
            log.debug("Already back: %s", source.name)
        elif source.exists():
            return f"another file now has the old name {source.name}"
        else:
            target.rename(source)
            log.debug("Restored: %s -> %s", target.name, source.name)
    except OSError as exc:
        return str(exc)
    return ""
