"""The journal is refused, rebuilt or left alone when it should be, and never costs a photo."""

import json
import sqlite3
import subprocess
import sys
from contextlib import closing

import pytest
from helpers import make_image, snapshot

from dubframe import changes, shutdown
from dubframe.journal import SCHEMA_VERSION, Journal


@pytest.fixture
def two(photos):
    make_image(photos / "a.png", "red")
    make_image(photos / "b.png", "green")
    return snapshot(photos)


def test_plan_is_on_disk_before_the_first_rename(run, photos, work, two, monkeypatch):
    seen = []

    def look(change):
        (work / "copy.db").write_bytes((work / "rename_log.db").read_bytes())
        with closing(sqlite3.connect(work / "copy.db")) as copy:
            seen.append(copy.execute("SELECT state FROM changes").fetchall())
        return "not today"

    monkeypatch.setattr(changes, "apply_change", look)
    run("--input", photos, "--apply")

    assert seen[0] == [("planned",), ("planned",)]


@pytest.mark.parametrize("content", [b"not a database" * 100, "someone else's"])
def test_unusable_journal_stops_the_run(run, photos, work, two, caplog, content):
    journal = work / "rename_log.db"
    if isinstance(content, bytes):
        journal.write_bytes(content)
    else:
        with closing(sqlite3.connect(journal)) as other:
            other.execute("CREATE TABLE precious (data)")
    before = journal.read_bytes()

    assert run("--input", photos, "--apply") == 2

    assert snapshot(photos) == two
    assert journal.read_bytes() == before
    assert "No photo was changed" in caplog.text


def test_journal_from_a_newer_version_is_left_alone(run, photos, work, two, caplog):
    run("--input", photos, "--apply")
    renamed = snapshot(photos)
    db = sqlite3.connect(work / "rename_log.db")
    db.execute(f"PRAGMA user_version = {SCHEMA_VERSION + 1}")
    db.close()

    assert run("--undo", work / "rename_log.json") == 2

    assert snapshot(photos) == renamed
    assert "newer Dubframe" in caplog.text


def test_two_runs_cannot_share_a_log(run, photos, work, two, caplog):
    holder = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import sys; from pathlib import Path; from dubframe.journal import Journal\n"
            "with Journal(Path('rename_log.json'), create=True):\n"
            "    print('open', flush=True); sys.stdin.read()",
        ],
        cwd=work,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert holder.stdout.readline().strip() == "open"
        assert run("--input", photos, "--apply") == 2
    finally:
        holder.communicate("", timeout=30)

    assert snapshot(photos) == two
    assert "Another Dubframe run" in caplog.text
    assert run("--input", photos, "--apply") == 0


def test_lost_journal_is_rebuilt_from_the_record(run, photos, work, two):
    run("--input", photos, "--apply")
    (work / "rename_log.db").unlink()

    assert run("--undo", work / "rename_log.json") == 0

    assert snapshot(photos) == two


def test_undo_accepts_the_journal_itself(run, photos, work, two):
    run("--input", photos, "--apply")
    (work / "rename_log.json").unlink()

    assert run("--undo", work / "rename_log.db") == 0

    assert snapshot(photos) == two


def test_ctrl_c_between_renames_stops_and_can_be_undone(run, photos, work, two, monkeypatch):
    real = changes.apply_change

    def rename_then_stop(change):
        shutdown.requested = True
        return real(change)

    monkeypatch.setattr(changes, "apply_change", rename_then_stop)
    run("--input", photos)
    assert run("--apply-csv", work / "proposals.csv") == 130
    monkeypatch.setattr(shutdown, "requested", False)
    assert len(set(snapshot(photos)) - set(two)) == 1

    assert run("--undo", work / "rename_log.json") == 0

    assert snapshot(photos) == two


def test_chosen_run_can_be_undone(run, photos, work, two, capsys):
    run("--input", photos, "--apply")
    make_image(photos / "c.png", "blue")
    run("--input", photos, "--apply", "--checkpoint", work / "second.json")
    log = work / "rename_log.json"
    second = json.loads(log.read_text(encoding="utf-8"))["runs"][1]
    (photos / second["changes"][0]["to"]).unlink()

    assert run("--undo", log) == 1
    assert "use --undo-run 1" in capsys.readouterr().out

    run("--undo", log, "--undo-run", 1)
    assert "Undoing run 1" in capsys.readouterr().out
    assert run("--undo", log, "--undo-run", 7) == 2


def test_undo_run_needs_undo(run, work):
    with pytest.raises(SystemExit):
        run("--undo-run", 1)


def test_unwritable_record_does_not_stop_undo(run, photos, work, two):
    (work / "rename_log.json.part").mkdir()

    assert run("--input", photos, "--apply") == 0
    assert run("--undo", work / "rename_log.db") == 0

    assert snapshot(photos) == two


def test_large_file_numbers_fit(work, photos, two):
    """Windows gives files numbers up to 128 bits, which SQLite's integers can't hold."""
    change = changes.Change("rename", photos / "a.png", photos / "z.png")
    change.remember_file()
    change.inode = str(2**127)
    with Journal(work / "log.json", create=True) as journal:
        run = journal.start_run("rename", [change])
        assert journal.changes(run)[0].inode == str(2**127)
