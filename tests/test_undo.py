"""Undo puts every photo back, whatever happened in between."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from crash_during_apply import CRASHED
from helpers import known_fault, make_image, snapshot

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
    assert not (work / "rename_log.json").exists()


def test_undo_never_overwrites_a_new_photo(run, photos, work, three):
    run("--input", photos, "--apply")
    newcomer = make_image(photos / "a.png", "yellow")
    newcomer_bytes = newcomer.read_bytes()

    assert run("--undo", work / "rename_log.json") == 1

    after = snapshot(photos)
    assert newcomer.read_bytes() == newcomer_bytes
    assert three["a.png"] in after.values(), "the photo that couldn't go back must survive"
    assert after["b.png"] == three["b.png"]
    assert (work / "rename_log.json").exists(), "the log is kept while something is left to undo"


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

    assert snapshot(photos) == before


@known_fault(5, "the log is only written after the whole run")
def test_undo_after_a_crash_partway(run, photos, work, three):
    run("--input", photos)
    log = work / "rename_log.json"
    crash = python(TESTS / "crash_during_apply.py", work / "proposals.csv", log, 2, cwd=work)
    if crash.returncode != CRASHED or len(set(snapshot(photos)) - set(three)) != 2:
        pytest.fail(f"the crash did not happen as planned: {crash.stderr}", pytrace=False)

    run("--undo", log)

    assert snapshot(photos) == three


@known_fault(5, "undo refuses copies because the original still exists")
def test_undo_removes_copies_and_keeps_originals(run, photos, work, three):
    out = work / "out"
    run("--input", photos, "--copy", "--output-dir", out)

    run("--undo", work / "rename_log.json")

    assert snapshot(photos) == three
    assert snapshot(out) == {}


@known_fault(5, "a damaged log is replaced without a warning")
def test_damaged_log_is_kept(run, photos, work, three):
    damaged = '[{"original": "old.png", '
    (work / "rename_log.json").write_text(damaged, encoding="utf-8")

    run("--input", photos, "--apply")

    kept = [path.read_text(encoding="utf-8") for path in work.glob("rename_log*")]
    assert any(damaged in text for text in kept)


@known_fault(5, "the log stores paths relative to the folder you ran it from")
def test_undo_works_from_another_folder(run, photos, work, three, monkeypatch):
    run("--input", "photos", "--apply")
    elsewhere = work / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)

    run("--undo", work / "rename_log.json")

    assert snapshot(photos) == three


@known_fault(5, "undo reverses every run in the log, not the last one")
def test_undo_reverses_only_the_last_run(run, photos, work):
    make_image(photos / "a.png", "red")
    run("--input", photos, "--apply")
    make_image(photos / "b.png", "blue")
    after_first_run = snapshot(photos)
    run("--input", photos, "--apply", "--checkpoint", work / "second.json")

    run("--undo", work / "rename_log.json")

    assert snapshot(photos) == after_first_run


@known_fault(5, "photos already restored count as failures the second time")
def test_undo_can_be_finished_later(run, photos, work, three):
    run("--input", photos, "--apply")
    log = work / "rename_log.json"
    moved = photos / "plain-green-square__64x48.png"
    moved.rename(work / "moved-away.png")
    assert run("--undo", log) == 1

    (work / "moved-away.png").rename(moved)

    assert run("--undo", log) == 0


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


def test_captioning_without_the_ai_libraries_says_what_is_missing(photos, work, three):
    result = python("-c", NO_AI, "--input", photos, "--apply", cwd=work)

    assert result.returncode == 2
    assert "Captioning needs torch, which is not installed" in result.stderr
    assert "Traceback" not in result.stderr
    assert snapshot(photos) == three


def test_undo_with_no_log_changes_nothing(run, photos, work, three):
    run("--undo", work / "rename_log.json")
    assert snapshot(photos) == three


def test_log_format_is_the_one_older_versions_wrote(run, photos, work, three):
    """Step 5 replaces this log. Undo has to keep reading files in this shape."""
    renamed = photos / "renamed.png"
    (photos / "a.png").rename(renamed)
    entry = {"original": str(photos / "a.png"), "renamed": str(renamed), "mode": "rename"}
    (work / "old.json").write_text(json.dumps([entry]), encoding="utf-8")

    assert run("--undo", work / "old.json") == 0

    assert snapshot(photos) == three
