"""The journal: what is about to change is written down before anything does.

A log such as ``rename_log.json`` is two files. ``rename_log.db`` is the journal, an SQLite
database that survives a crash or a power cut at any point. ``rename_log.json`` is a readable
copy of it, written after every run. If the database is ever lost, it is rebuilt from the copy.
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import time
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from . import __version__

log = logging.getLogger(__name__)

# Marks an SQLite file as a Dubframe journal ("DubF"), so no other database is ever touched.
APPLICATION_ID = 0x44756246
SCHEMA_VERSION = 1
RECORD_FORMAT = "dubframe-record"

# Confirmations are saved in groups, because each save waits for the disk. A crash loses at most
# one group, and settle() works those out from where the files are.
SAVE_EVERY = 50
SAVE_SECONDS = 1.0

# ``kind`` is text and has no fixed list, so resized photos can be added without a new schema.
SCHEMA = """
CREATE TABLE runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT NOT NULL,
    state TEXT NOT NULL,  -- applying | applied | stopped | undoing | partly undone | undone
    started TEXT NOT NULL,
    finished TEXT,
    version TEXT NOT NULL,
    left_alone INTEGER NOT NULL DEFAULT 0,
    settings TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE changes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run INTEGER NOT NULL REFERENCES runs (id),
    kind TEXT NOT NULL,
    source TEXT NOT NULL,
    target TEXT NOT NULL,
    inode TEXT,
    size INTEGER,
    modified INTEGER,
    state TEXT NOT NULL,  -- planned | done | skipped | undone
    note TEXT NOT NULL DEFAULT ''
);
CREATE INDEX changes_by_run ON changes (run, state);
"""


class JournalError(Exception):
    """The journal can't be used. Raised before any photo is changed."""


@dataclass
class Change:
    kind: str  # rename | copy
    source: Path
    target: Path
    inode: str | None = None  # text, because Windows file numbers don't fit SQLite's integers
    size: int | None = None
    modified: int | None = None
    state: str = "planned"
    note: str = ""
    id: int = 0

    def remember_file(self) -> None:
        """Note which file this is, so it can be recognized after a crash."""
        try:
            info = self.source.stat()
        except OSError:
            return
        self.inode, self.size, self.modified = str(info.st_ino), info.st_size, info.st_mtime_ns

    def is_at(self, path: Path, *, strict: bool) -> bool:
        """Whether ``path`` holds the file this change is about."""
        if self.size is None:
            return False
        try:
            info = path.stat()
        except OSError:
            return False
        if (info.st_size, info.st_mtime_ns) != (self.size, self.modified):
            return False
        return not strict or str(info.st_ino) == self.inode

    def is_someone_else(self, path: Path) -> bool:
        """Whether ``path`` is known to hold another file."""
        return self.size is not None and not self.is_at(path, strict=False)


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def files_for(log_path: Path) -> tuple[Path, Path]:
    """The readable record and the database that belong to a log path."""
    if log_path.suffix.lower() == ".db":
        return log_path.with_suffix(".json"), log_path
    return log_path, log_path.with_suffix(".db")


def exists(log_path: Path) -> bool:
    return any(path.is_file() for path in files_for(log_path))


class Journal:
    """One log. Holds a lock while open, so two runs can't write to it at once."""

    def __init__(self, log_path: Path, *, create: bool) -> None:
        self.record_path, self.path = (path.absolute() for path in files_for(log_path))
        if not create and not exists(log_path):
            raise JournalError(f"Undo log not found: {log_path}")

        old_runs = self._read_record(give_up=not create)
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.db = sqlite3.connect(self.path, timeout=2, isolation_level=None)
        except (OSError, sqlite3.Error) as exc:
            raise JournalError(f"Can't open the undo journal {self.path}: {exc}") from exc
        self._unsaved = 0
        self._saved_at = time.monotonic()
        try:
            self._prepare()
            self._import(old_runs)
        except sqlite3.OperationalError as exc:
            self.db.close()
            if "locked" in str(exc):
                raise JournalError(f"Another Dubframe run is using {self.path}") from exc
            raise JournalError(f"Can't use the undo journal {self.path}: {exc}") from exc
        except sqlite3.DatabaseError as exc:
            self.db.close()
            raise JournalError(
                f"The undo journal {self.path} is damaged: {exc}. Move it away, and it will be "
                f"rebuilt from {self.record_path.name} if that file is there."
            ) from exc
        except JournalError:
            self.db.close()
            raise

    def __enter__(self) -> Journal:
        return self

    def __exit__(self, exc_type, *_exc) -> None:
        try:
            if exc_type is None or not issubclass(exc_type, sqlite3.Error):
                self.save()
        finally:
            self.db.close()

    def _prepare(self) -> None:
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA locking_mode = EXCLUSIVE")
        self.db.execute("PRAGMA synchronous = FULL")
        self.db.execute("BEGIN EXCLUSIVE")
        application = self.db.execute("PRAGMA application_id").fetchone()[0]
        version = self.db.execute("PRAGMA user_version").fetchone()[0]
        tables = self.db.execute("SELECT count(*) FROM sqlite_master").fetchone()[0]
        if application == 0 and tables == 0:
            for statement in SCHEMA.split(";\n"):
                if statement.strip():
                    self.db.execute(statement)
            self.db.execute(f"PRAGMA application_id = {APPLICATION_ID}")
            self.db.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        elif application != APPLICATION_ID:
            raise JournalError(f"{self.path} is not a Dubframe journal, so it was left alone")
        elif version > SCHEMA_VERSION:
            raise JournalError(f"{self.path} was written by a newer Dubframe")
        self.db.execute("COMMIT")

    # ── Writing ──────────────────────────────────────────────────────────────

    def start_run(
        self, kind: str, changes: list[Change], *, left_alone: int = 0, settings: dict | None = None
    ) -> int:
        """Write down everything a run is about to do. It is on disk when this returns."""
        self.save()
        self.db.execute("BEGIN")
        run = self._insert_run(kind, "applying", now(), None, __version__, left_alone, settings)
        self._insert_changes(run, changes)
        self.db.execute("COMMIT")
        return run

    def _insert_run(self, kind, state, started, finished, version, left_alone, settings) -> int:
        cursor = self.db.execute(
            "INSERT INTO runs (kind, state, started, finished, version, left_alone, settings) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (kind, state, started, finished, version, left_alone, json.dumps(settings or {})),
        )
        return cursor.lastrowid

    def _insert_changes(self, run: int, changes: Iterable[Change]) -> None:
        for change in changes:
            cursor = self.db.execute(
                "INSERT INTO changes (run, kind, source, target, inode, size, modified, state, "
                "note) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    run,
                    change.kind,
                    str(change.source),
                    str(change.target),
                    change.inode,
                    change.size,
                    change.modified,
                    change.state,
                    change.note,
                ),
            )
            change.id = cursor.lastrowid

    def mark(self, change: Change, state: str, note: str = "") -> None:
        """Confirm what happened to one change."""
        if not self.db.in_transaction:
            self.db.execute("BEGIN")
        change.state, change.note = state, note
        self.db.execute(
            "UPDATE changes SET state = ?, note = ? WHERE id = ?", (state, note, change.id)
        )
        self._unsaved += 1
        if self._unsaved >= SAVE_EVERY or time.monotonic() - self._saved_at > SAVE_SECONDS:
            self.save()

    def set_state(self, run: int, state: str, *, finished: bool = False) -> None:
        if not self.db.in_transaction:
            self.db.execute("BEGIN")
        self.db.execute("UPDATE runs SET state = ? WHERE id = ?", (state, run))
        if finished:
            self.db.execute("UPDATE runs SET finished = ? WHERE id = ?", (now(), run))
        self.save()

    def save(self) -> None:
        if self.db.in_transaction:
            self.db.execute("COMMIT")
        self._unsaved = 0
        self._saved_at = time.monotonic()

    # ── Reading ──────────────────────────────────────────────────────────────

    def runs(self) -> list[sqlite3.Row]:
        return self.db.execute("SELECT * FROM runs ORDER BY id").fetchall()

    def changes(self, run: int, state: str | None = None) -> list[Change]:
        rows = self.db.execute(
            "SELECT * FROM changes WHERE run = ? AND (? IS NULL OR state = ?) ORDER BY id",
            (run, state, state),
        )
        return [
            Change(
                kind=row["kind"],
                source=Path(row["source"]),
                target=Path(row["target"]),
                inode=row["inode"],
                size=row["size"],
                modified=row["modified"],
                state=row["state"],
                note=row["note"],
                id=row["id"],
            )
            for row in rows
        ]

    def latest_to_undo(self, before: int | None = None) -> sqlite3.Row | None:
        """The newest run that still has something to undo."""
        return self.db.execute(
            "SELECT * FROM runs WHERE (? IS NULL OR id < ?) AND EXISTS "
            "(SELECT 1 FROM changes WHERE run = runs.id AND state = 'done') "
            "ORDER BY id DESC LIMIT 1",
            (before, before),
        ).fetchone()

    # ── The readable record ──────────────────────────────────────────────────

    def export(self) -> None:
        """Rewrite the readable copy. The journal stays right even if this fails."""
        runs = []
        for run in self.runs():
            changes = self.changes(run["id"])
            runs.append(
                {
                    "run": run["id"],
                    "action": run["kind"],
                    "state": run["state"],
                    "started": run["started"],
                    "finished": run["finished"],
                    "dubframe_version": run["version"],
                    "counts": {
                        **Counter(change.state for change in changes),
                        "left_alone": run["left_alone"],
                    },
                    "settings": json.loads(run["settings"]),
                    "changes": [
                        {
                            "state": change.state,
                            "action": change.kind,
                            "from": str(change.source),
                            "to": str(change.target),
                            **({"note": change.note} if change.note else {}),
                        }
                        for change in changes
                    ],
                }
            )
        record = {
            "format": RECORD_FORMAT,
            "format_version": 1,
            "about": f"A readable copy of {self.path.name}, which is what undo uses.",
            "runs": runs,
        }
        text = json.dumps(record, ensure_ascii=False, indent=2)
        partial = self.record_path.with_name(self.record_path.name + ".part")
        try:
            partial.write_text(text + "\n", encoding="utf-8")
            os.replace(partial, self.record_path)
        except OSError as exc:
            log.warning("Couldn't update %s: %s. Undo still works.", self.record_path, exc)

    def _read_record(self, *, give_up: bool) -> list[dict]:
        """Read runs that only the JSON file knows about, and set that file aside."""
        if not self.record_path.is_file():
            return []
        try:
            data = json.loads(self.record_path.read_text(encoding="utf-8"))
            if isinstance(data, list):
                runs = [old_log_as_run(data, self.record_path.parent)] if data else []
                set_aside_as = "old-format"
            elif data["format"] == RECORD_FORMAT:
                if self.path.exists():
                    return []
                log.warning("%s is missing. Rebuilding it from the record.", self.path.name)
                return [record_as_run(run) for run in data["runs"]]
            else:
                raise ValueError("unknown format")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            if give_up and not self.path.exists():
                raise JournalError(f"Can't read the undo log {self.record_path}: {exc}") from exc
            log.warning("%s can't be read (%s)", self.record_path, exc)
            runs, set_aside_as = [], "damaged"
        self._aside = set_aside_as
        return runs

    def _import(self, runs: list[dict]) -> None:
        if runs:
            self.db.execute("BEGIN")
            for run in runs:
                changes = run.pop("changes")
                self._insert_changes(self._insert_run(**run), changes)
            self.db.execute("COMMIT")
        label = getattr(self, "_aside", None)
        if label:
            kept = free_name(self.record_path, label)
            try:
                self.record_path.rename(kept)
            except OSError as exc:
                raise JournalError(f"Can't set {self.record_path} aside: {exc}") from exc
            log.warning("Kept the earlier %s as %s", self.record_path.name, kept.name)


def free_name(path: Path, label: str) -> Path:
    candidate = path.with_name(f"{path.stem}.{label}{path.suffix}")
    number = 2
    while candidate.exists():
        candidate = path.with_name(f"{path.stem}.{label}-{number}{path.suffix}")
        number += 1
    return candidate


def old_log_as_run(entries: list[dict], folder: Path) -> dict:
    """The log the old scripts wrote: a plain list, with paths that could be relative."""

    def locate(name: str, other: str) -> tuple[Path, Path]:
        # Relative paths started from the folder the script ran in, where the log was too.
        here, there = folder / name, folder / other
        if not here.exists() and not there.exists() and Path(name).exists():
            return Path(name).absolute(), Path(other).absolute()
        return here, there

    changes = []
    for entry in entries:
        target, source = locate(entry["renamed"], entry["original"])
        kind = entry.get("mode", "rename")
        if kind not in ("rename", "copy"):
            raise ValueError(f"unknown mode {kind!r}")
        changes.append(Change(kind, source, target, state="done"))
    return {
        "kind": changes[0].kind,
        "state": "applied",
        "started": now(),
        "finished": now(),
        "version": "before 0.1.0",
        "left_alone": 0,
        "settings": {"imported": "a log from the old scripts, which can hold several runs"},
        "changes": changes,
    }


def record_as_run(run: dict) -> dict:
    return {
        "kind": run["action"],
        "state": run["state"],
        "started": run["started"],
        "finished": run["finished"],
        "version": run["dubframe_version"],
        "left_alone": run["counts"]["left_alone"],
        "settings": run["settings"],
        "changes": [
            Change(
                kind=change["action"],
                source=Path(change["from"]),
                target=Path(change["to"]),
                state=change["state"],
                note=change.get("note", ""),
            )
            for change in run["changes"]
        ],
    }
