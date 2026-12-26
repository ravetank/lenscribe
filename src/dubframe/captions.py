"""Finished captions, kept so that no photo is captioned twice for nothing.

A caption belongs to the contents of a photo and to the settings that made it. So a photo keeps
its caption when it is renamed or moved, and gets a new one when the picture, the model, the
prompt or the image size changes.
"""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
from pathlib import Path
from threading import Lock

from .folders import data_folder

log = logging.getLogger(__name__)

# Marks an SQLite file as Dubframe captions ("DubC"), so no other database is ever touched.
APPLICATION_ID = 0x44756243
SCHEMA_VERSION = 1
SCHEMA = (
    "CREATE TABLE settings (id INTEGER PRIMARY KEY, described TEXT NOT NULL UNIQUE)",
    """
    CREATE TABLE captions (
        photo TEXT NOT NULL,  -- SHA-256 of the whole file
        settings INTEGER NOT NULL REFERENCES settings (id),
        caption TEXT NOT NULL,
        PRIMARY KEY (photo, settings)
    ) WITHOUT ROWID
    """,
)
SQLITE_HEADER = b"SQLite format 3\x00"

# What earlier versions kept beside the photos. Its captions belong to file names, not to photos.
OLD_FILE = ".caption_checkpoint.json"


class CaptionsError(Exception):
    """The file with finished captions can't be used."""


def default_path() -> Path:
    """One file for every folder, so a photo can move between folders and keep its caption."""
    return data_folder() / "captions.db"


def fingerprint(photo: Path) -> str:
    with photo.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


class Captions:
    """The captions made with one set of settings."""

    def __init__(self, path: Path, settings: dict[str, object]) -> None:
        self.path = path.absolute()
        self._warned = False
        self._lock = Lock()  # several photos are captioned at once
        set_aside_if_unusable(self.path)
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            # Another run may be saving a caption, so wait for it.
            self.db = sqlite3.connect(
                self.path, timeout=30, isolation_level=None, check_same_thread=False
            )
            try:
                self._prepare()
                self.settings = self._number_of(settings)
                rows = self.db.execute(
                    "SELECT photo, caption FROM captions WHERE settings = ?", (self.settings,)
                )
                self.known: dict[str, str] = dict(rows.fetchall())
            except BaseException:
                self.db.close()
                raise
        except (OSError, sqlite3.Error) as exc:
            raise CaptionsError(f"The captions file {self.path} can't be used: {exc}") from exc
        log.info("Found %d finished captions for these settings", len(self.known))

    def __enter__(self) -> Captions:
        return self

    def __exit__(self, *_exc) -> None:
        self.db.close()

    def _prepare(self) -> None:
        self.db.execute("BEGIN IMMEDIATE")
        application = self.db.execute("PRAGMA application_id").fetchone()[0]
        version = self.db.execute("PRAGMA user_version").fetchone()[0]
        tables = self.db.execute("SELECT count(*) FROM sqlite_master").fetchone()[0]
        if application == 0 and tables == 0:
            for statement in SCHEMA:
                self.db.execute(statement)
            self.db.execute(f"PRAGMA application_id = {APPLICATION_ID}")
            self.db.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        elif application != APPLICATION_ID:
            raise CaptionsError(f"{self.path} belongs to another program, so it was left alone")
        elif version > SCHEMA_VERSION:
            raise CaptionsError(f"{self.path} was written by a newer Dubframe")
        self.db.execute("COMMIT")

    def _number_of(self, settings: dict[str, object]) -> int:
        described = json.dumps(settings, ensure_ascii=False, sort_keys=True)
        self.db.execute("INSERT OR IGNORE INTO settings (described) VALUES (?)", (described,))
        row = self.db.execute("SELECT id FROM settings WHERE described = ?", (described,))
        return row.fetchone()[0]

    def get(self, photo: str) -> str | None:
        return self.known.get(photo)

    def save(self, photo: str, caption: str) -> None:
        """Keep a caption. It is on disk when this returns, unless the disk refuses."""
        if not caption.strip():
            return  # the model said nothing, so ask again next time
        self.known[photo] = caption
        try:
            with self._lock:
                self.db.execute(
                    "INSERT OR REPLACE INTO captions (photo, settings, caption) VALUES (?, ?, ?)",
                    (photo, self.settings, caption),
                )
        except sqlite3.Error as exc:
            # The captions themselves are still good, so losing the shortcut is no reason to stop.
            with self._lock:  # several photos finish at the same time
                warned, self._warned = self._warned, True
            if not warned:
                log.warning("Captions can't be kept for the next run in %s: %s", self.path, exc)


def set_aside_if_unusable(path: Path) -> None:
    """Move an old or damaged captions file out of the way. Refuse a file that isn't ours."""
    try:
        with path.open("rb") as file:
            start = file.read(len(SQLITE_HEADER))
    except FileNotFoundError:
        return
    except OSError as exc:
        raise CaptionsError(f"The captions file {path} can't be read: {exc}") from exc
    if not start:
        return
    if start.lstrip().startswith(b"{"):
        set_aside(
            path,
            "old-format",
            "Captions from an earlier version were set aside in %s and aren't used, because they "
            "went by file name and could end up on the wrong photo",
        )
    elif start != SQLITE_HEADER:
        raise CaptionsError(f"{path} isn't a captions file, so it was left alone")
    elif is_damaged(path):
        set_aside(path, "damaged", "The captions file was damaged. It was set aside in %s")


def is_damaged(path: Path) -> bool:
    db = sqlite3.connect(path, timeout=30)
    try:
        return db.execute("PRAGMA quick_check(1)").fetchone()[0] != "ok"
    except sqlite3.OperationalError:
        return False  # busy or not readable, which opening it will report
    except sqlite3.DatabaseError:
        return True
    finally:
        db.close()


def set_aside(path: Path, why: str, message: str) -> None:
    number = 1
    kept = path.with_suffix(f".{why}{path.suffix}")
    while kept.exists():
        number += 1
        kept = path.with_suffix(f".{why}-{number}{path.suffix}")
    try:
        path.rename(kept)
    except OSError as exc:
        raise CaptionsError(f"{path} is in the way and can't be moved: {exc}") from exc
    log.warning(message, kept)
