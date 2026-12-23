"""Applying renames never loses or overwrites a photo."""

import json

import pytest
from helpers import known_fault, make_image, read_rows, snapshot, write_rows


@pytest.fixture
def proposed(run, photos, work):
    """Three photos and the untouched CSV proposed for them."""
    for name, colour in (("a.png", "red"), ("b.png", "green"), ("c.png", "blue")):
        make_image(photos / name, colour)
    run("--input", photos)
    return read_rows(work / "proposals.csv")


def apply_rows(run, work, rows, **options):
    write_rows(work / "edited.csv", rows, **options)
    return run("--apply-csv", work / "edited.csv")


def test_apply_renames_in_place(run, photos, work):
    make_image(photos / "a.png")
    contents = sorted(snapshot(photos).values())

    assert run("--input", photos, "--apply") == 0

    assert list(snapshot(photos)) == ["plain-red-square__64x48.png"]
    assert sorted(snapshot(photos).values()) == contents


def test_edited_csv_is_followed(run, photos, work, proposed):
    before = snapshot(photos)
    proposed[0]["proposed_name"] = "my-edit.png"

    assert apply_rows(run, work, [proposed[0], proposed[2]]) == 0

    after = snapshot(photos)
    assert after["my-edit.png"] == before["a.png"]
    assert after["b.png"] == before["b.png"], "a deleted row's photo must be left alone"
    assert after["plain-blue-square__64x48.png"] == before["c.png"]


@pytest.mark.parametrize("status", ["error", "same-name", "skipped"])
def test_only_ready_rows_are_applied(run, photos, work, proposed, status):
    before = snapshot(photos)
    for row in proposed:
        row["status"] = status

    apply_rows(run, work, proposed)

    assert snapshot(photos) == before


def test_taken_and_repeated_names_never_overwrite(run, photos, work, proposed, capsys):
    make_image(photos / "taken.png", "yellow")
    before = snapshot(photos)
    proposed[0]["proposed_name"] = "taken.png"
    proposed[1]["proposed_name"] = "same.png"
    proposed[2]["proposed_name"] = "same.png"

    apply_rows(run, work, proposed)

    after = snapshot(photos)
    assert sorted(after.values()) == sorted(before.values())
    assert after["taken.png"] == before["taken.png"]
    assert after["same.png"] == before["b.png"]
    assert "Applied: 1 | Skipped: 2" in capsys.readouterr().out


def test_missing_csv_is_an_error(run, work):
    assert run("--apply-csv", work / "nowhere.csv") == 2


@known_fault(6, "a folder path in a name stops the run partway", raises=ValueError)
def test_bad_name_is_caught_before_any_rename(run, photos, work, proposed):
    before = snapshot(photos)
    proposed[1]["proposed_name"] = "sub/x.png"

    apply_rows(run, work, proposed)

    assert snapshot(photos) == before


@known_fault(6, "a missing column crashes", raises=KeyError)
def test_missing_column_is_reported(run, photos, work, proposed):
    assert apply_rows(run, work, proposed, fields=["source_path", "status"]) != 0


@known_fault(6, "a CSV saved by Excel as UTF-8 crashes", raises=KeyError)
def test_csv_with_a_byte_order_mark_is_read(run, photos, work, proposed):
    assert apply_rows(run, work, proposed, encoding="utf-8-sig") == 0
    assert "plain-red-square__64x48.png" in snapshot(photos)


@known_fault(6, "bad rows are accepted or dropped without a word")
@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("proposed_name", ""),
        ("proposed_name", "a.exe"),
        ("proposed_name", "con.png"),
        ("source_path", "gone.png"),
    ],
    ids=["blank name", "changed extension", "name Windows can't use", "missing photo"],
)
def test_bad_row_is_refused_and_reported(run, photos, work, proposed, column, value):
    before = snapshot(photos)
    proposed[0][column] = value

    code = apply_rows(run, work, proposed)

    assert code != 0
    assert snapshot(photos) == before


def test_ctrl_c_while_captioning_renames_nothing(run, photos, work, stop_after, capsys):
    for index in range(6):
        make_image(photos / f"{index}.png", size=(64 + index, 48))
    before = snapshot(photos)
    stop_after(3)

    assert run("--input", photos, "--apply") == 130

    assert "No photo was changed" in capsys.readouterr().out
    assert not (work / "rename_log.db").exists()
    assert snapshot(photos) == before


def test_every_run_leaves_a_readable_record(run, photos, work, proposed):
    proposed[2]["status"] = "error"
    proposed[1]["proposed_name"] = "a.png"
    first, *_ = rows = [proposed[1], proposed[0], proposed[2]]
    apply_rows(run, work, rows)

    record = json.loads((work / "rename_log.json").read_text(encoding="utf-8"))
    (only,) = record["runs"]
    assert (only["action"], only["state"]) == ("rename", "applied")
    assert only["settings"]["apply_csv"] == str(work / "edited.csv")
    assert only["dubframe_version"]
    skipped, done = only["changes"]
    assert skipped["state"] == "skipped" and "already exists" in skipped["note"]
    assert skipped["from"] == first["source_path"]
    assert done["state"] == "done"
    assert done["to"] == str(photos / proposed[0]["proposed_name"])
    assert only["counts"] == {"skipped": 1, "done": 1, "left_alone": 0}
