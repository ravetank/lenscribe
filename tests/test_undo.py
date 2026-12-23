"""Undo puts every photo back, whatever happened in between."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from crash import CRASHED
from helpers import make_image, snapshot, write_rows

TESTS = Path(__file__).parent
SOURCE = TESTS.parent / "src"


def python(*args, cwd):
    """Run Python in a fresh process, with the stand-in AI libraries."""
    paths = [str(SOURCE), str(TESTS / "stubs")]
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(paths)}
    command = [sys.executable, *map(str, args)]
    return subprocess.run(command, cwd=cwd, env=env, capture_output=True, text=True, timeout=60)


@pytest.fixture
def three(photos):
    for name, colour in (("a.png", "red"), ("b.png", "green"), ("c.png", "blue")):
        make_image(photos / name, colour)
    return snapshot(photos)


def test_undo_restores_names_and_contents(run, photos, work, three):
    run("--input", photos, "--apply")
    assert snapshot(photos) != three

    assert run("--undo", work / "rename_log.json") == 0
    assert snapshot(photos) == three

    assert run("--undo", work / "rename_log.json") == 0
    assert snapshot(photos) == three, "there is nothing left to undo"


def test_undo_never_overwrites_a_new_photo(run, photos, work, three):
    run("--input", photos, "--apply")
    newcomer = make_image(photos / "a.png", "yellow")
    newcomer_bytes = newcomer.read_bytes()

    assert run("--undo", work / "rename_log.json") == 1

    after = snapshot(photos)
    assert newcomer.read_bytes() == newcomer_bytes
    assert three["a.png"] in after.values(), "the photo that couldn't go back must survive"
    assert after["b.png"] == three["b.png"]

    newcomer.unlink()
    assert run("--undo", work / "rename_log.json") == 0
    assert snapshot(photos) == three


def test_undo_reverses_a_chain_of_renames(run, photos, work):
    make_image(photos / "one.png", "red")
    before = snapshot(photos)
    csv_path = work / "chain.csv"
    for source, target in (("one.png", "two.png"), ("two.png", "three.png")):
        csv_path.write_text(
            f"source_path,proposed_name,status\n{photos / source},{target},ready\n",
            encoding="utf-8",
        )
        run("--apply-csv", csv_path)
    assert list(snapshot(photos)) == ["three.png"]

    run("--undo", work / "rename_log.json")
    assert list(snapshot(photos)) == ["two.png"]
    run("--undo", work / "rename_log.json")

    assert snapshot(photos) == before


def test_undo_removes_copies_and_keeps_originals(run, photos, work, three):
    out = work / "out"
    run("--input", photos, "--copy", "--output-dir", out)

    run("--undo", work / "rename_log.json")

    assert snapshot(photos) == three
    assert snapshot(out) == {}


def test_damaged_log_is_kept(run, photos, work, three):
    damaged = '[{"original": "old.png", '
    (work / "rename_log.json").write_text(damaged, encoding="utf-8")

    run("--input", photos, "--apply")

    assert (work / "rename_log.damaged.json").read_text(encoding="utf-8") == damaged
    run("--undo", work / "rename_log.json")
    assert snapshot(photos) == three


def test_undo_works_from_another_folder(run, photos, work, three, monkeypatch):
    run("--input", "photos", "--apply")
    elsewhere = work / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)

    run("--undo", work / "rename_log.json")

    assert snapshot(photos) == three


def test_undo_reverses_only_the_last_run(run, photos, work):
    make_image(photos / "a.png", "red")
    run("--input", photos, "--apply")
    make_image(photos / "b.png", "blue")
    after_first_run = snapshot(photos)
    run("--input", photos, "--apply", "--checkpoint", work / "second.json")

    run("--undo", work / "rename_log.json")

    assert snapshot(photos) == after_first_run


def test_undo_can_be_finished_later(run, photos, work, three):
    run("--input", photos, "--apply")
    log = work / "rename_log.json"
    moved = photos / "plain-green-square__64x48.png"
    moved.rename(work / "moved-away.png")
    assert run("--undo", log) == 1

    (work / "moved-away.png").rename(moved)

    assert run("--undo", log) == 0
    assert snapshot(photos) == three


# Hides the AI libraries even on a machine that has them.
NO_AI = """
import runpy, sys
sys.modules["torch"] = sys.modules["transformers"] = None
runpy.run_module("dubframe", run_name="__main__", alter_sys=True)
"""


def test_undo_needs_no_ai_libraries(run, photos, work, three):
    run("--input", photos, "--apply")

    result = python("-c", NO_AI, "--undo", work / "rename_log.json", cwd=work)

    assert result.returncode == 0, result.stderr
    assert snapshot(photos) == three


def test_captions_from_a_server_need_no_ai_libraries(photos, work, three, server):
    options = ("--input", photos, "--apply", "--server", server.url)
    result = python("-c", NO_AI, *options, cwd=work)

    assert result.returncode == 0, result.stderr
    assert "Renamed: 3" in result.stdout


def test_the_old_engine_without_the_ai_libraries_says_what_is_missing(photos, work, three):
    options = ("--input", photos, "--apply", "--engine", "transformers")
    result = python("-c", NO_AI, *options, cwd=work)

    assert result.returncode == 2
    assert "--engine transformers needs torch, which is not installed" in result.stderr
    assert "Traceback" not in result.stderr
    assert snapshot(photos) == three


def test_undo_with_no_log_is_an_error(run, photos, work, three):
    assert run("--undo", work / "rename_log.json") == 2
    assert snapshot(photos) == three
    assert not (work / "rename_log.db").exists()


# ── Crashes ──────────────────────────────────────────────────────────────────


def crash(moment, count, *options, cwd):
    result = python(TESTS / "crash.py", moment, count, *options, cwd=cwd)
    if result.returncode != CRASHED:
        pytest.fail(f"it did not crash as planned: {result.stderr}", pytrace=False)


@pytest.fixture
def chain(photos, work):
    """Four renames in one CSV, where each photo takes the name the one before just left."""
    colours = ("red", "green", "blue", "yellow")
    for number, colour in enumerate(colours, 1):
        make_image(photos / f"{number}.png", colour)
    rows = [
        {
            "source_path": photos / f"{number}.png",
            "proposed_name": f"{number + 1}.png",
            "status": "ready",
        }
        for number in (4, 3, 2, 1)
    ]
    write_rows(work / "chain.csv", rows)
    return snapshot(photos)


@pytest.mark.parametrize("moment", ["before", "after"])
@pytest.mark.parametrize("count", [1, 2, 3, 4])
def test_undo_after_a_crash_at_any_rename(run, photos, work, chain, moment, count):
    log = work / "rename_log.json"
    crash(moment, count, "--apply-csv", work / "chain.csv", cwd=work)
    renamed = count - (moment == "before")
    assert (photos / "5.png").exists() == (renamed > 0)

    assert run("--undo", log) == 0

    assert snapshot(photos) == chain


@pytest.mark.parametrize("moment", ["before", "after"])
@pytest.mark.parametrize("count", [1, 2, 3, 4])
def test_undo_can_crash_too(run, photos, work, chain, moment, count):
    log = work / "rename_log.json"
    assert run("--apply-csv", work / "chain.csv") == 0
    crash(moment, count, "--undo", log, cwd=work)

    assert run("--undo", log) == 0

    assert snapshot(photos) == chain


def test_next_run_settles_a_crashed_one(run, photos, work, three):
    run("--input", photos)
    crash("after", 2, "--apply-csv", work / "proposals.csv", cwd=work)
    halfway = snapshot(photos)

    assert run("--input", photos, "--apply") == 0

    log = work / "rename_log.json"
    states = [entry["state"] for entry in json.loads(log.read_text(encoding="utf-8"))["runs"]]
    assert states == ["stopped", "applied"]
    run("--undo", log)
    assert snapshot(photos) == halfway
    run("--undo", log)
    assert snapshot(photos) == three


@pytest.mark.parametrize("count", [1, 2, 3])
def test_crash_halfway_through_a_copy(run, photos, work, three, count, server):
    out = work / "out"
    options = ("--input", photos, "--copy", "--output-dir", out, "--server", server.url)
    crash("during", count, *options, cwd=work)
    finished = {name for name in snapshot(out) if name.endswith(".png")}
    assert len(finished) == count - 1

    assert run("--undo", work / "rename_log.json") == 0

    assert snapshot(photos) == three
    assert snapshot(out) == {}


# ── Copies ───────────────────────────────────────────────────────────────────


@pytest.fixture
def copied(run, photos, work, three):
    out = work / "out"
    run("--input", photos, "--copy", "--output-dir", out)
    return out / "plain-red-square__64x48.png"


def test_undo_keeps_a_copy_that_was_edited(run, work, copied):
    copied.write_bytes(copied.read_bytes() + b"my edit")

    assert run("--undo", work / "rename_log.json") == 1

    assert list(snapshot(copied.parent)) == [copied.name]


def test_undo_keeps_a_copy_whose_original_is_gone(run, photos, work, copied, caplog):
    (photos / "a.png").unlink()

    assert run("--undo", work / "rename_log.json") == 1

    assert "a.png is gone" in caplog.text
    assert list(snapshot(copied.parent)) == [copied.name]


def test_copies_of_read_only_photos_can_be_undone(run, photos, work):
    source = make_image(photos / "a.png")
    source.chmod(0o444)
    out = work / "out"
    run("--input", photos, "--copy", "--output-dir", out)
    assert len(snapshot(out)) == 1

    assert run("--undo", work / "rename_log.json") == 0

    assert snapshot(out) == {}
    source.chmod(0o644)


# ── Logs from the old scripts ────────────────────────────────────────────────


def test_old_log_still_undoes(run, photos, work, three):
    (photos / "a.png").rename(photos / "renamed.png")
    entry = {
        "original": str(photos / "a.png"),
        "renamed": str(photos / "renamed.png"),
        "mode": "rename",
    }
    old = json.dumps([entry])
    (work / "old.json").write_text(old, encoding="utf-8")

    assert run("--undo", work / "old.json") == 0

    assert snapshot(photos) == three
    assert (work / "old.old-format.json").read_text(encoding="utf-8") == old


def test_old_log_with_relative_paths_undoes_from_anywhere(run, photos, work, three, monkeypatch):
    (photos / "a.png").rename(photos / "renamed.png")
    entry = {"original": "photos/a.png", "renamed": "photos/renamed.png", "mode": "rename"}
    (work / "rename_log.json").write_text(json.dumps([entry]), encoding="utf-8")
    (work / "elsewhere").mkdir()
    monkeypatch.chdir(work / "elsewhere")

    assert run("--undo", work / "rename_log.json") == 0

    assert snapshot(photos) == three


def test_new_runs_keep_an_old_log_reachable(run, photos, work, three):
    (photos / "a.png").rename(photos / "renamed.png")
    halfway = snapshot(photos)
    entry = {"original": str(photos / "a.png"), "renamed": str(photos / "renamed.png")}
    log = work / "rename_log.json"
    log.write_text(json.dumps([entry]), encoding="utf-8")

    run("--input", photos, "--apply")

    run("--undo", log)
    assert snapshot(photos) == halfway
    run("--undo", log)
    assert snapshot(photos) == three
