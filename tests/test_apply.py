"""Applying renames never loses or overwrites a photo."""

import json

import pytest
from helpers import apply_rows, make_image, snapshot

from dubframe import changes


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


def test_missing_csv_is_an_error(run, work):
    assert run("--apply-csv", work / "nowhere.csv") == 2


def test_ctrl_c_while_captioning_renames_nothing(run, photos, work, stop_after, capsys):
    for index in range(6):
        make_image(photos / f"{index}.png", size=(64 + index, 48))
    before = snapshot(photos)
    stop_after(3)

    assert run("--input", photos, "--apply") == 130

    assert "No photo was changed" in capsys.readouterr().out
    assert not (work / "rename_log.db").exists()
    assert snapshot(photos) == before


def test_every_run_leaves_a_readable_record(run, photos, work, proposed, monkeypatch):
    proposed[2]["status"] = "error"
    real = changes.apply_change

    def lose_a_photo(change):
        if change.source.name == "b.png":
            change.source.unlink()
        return real(change)

    monkeypatch.setattr(changes, "apply_change", lose_a_photo)
    apply_rows(run, work, proposed)

    record = json.loads((work / "rename_log.json").read_text(encoding="utf-8"))
    (only,) = record["runs"]
    assert (only["action"], only["state"]) == ("rename", "applied")
    assert only["settings"]["apply_csv"] == str(work / "edited.csv")
    assert only["dubframe_version"]
    done, skipped = only["changes"]
    assert skipped["state"] == "skipped" and "couldn't rename it" in skipped["note"]
    assert skipped["from"] == proposed[1]["source_path"]
    assert done["state"] == "done"
    assert done["to"] == str(photos / proposed[0]["proposed_name"])
    assert only["counts"] == {"skipped": 1, "done": 1, "left_alone": 0}


def test_a_name_taken_after_the_check_is_never_overwritten(
    run, photos, work, proposed, monkeypatch, capsys
):
    before = snapshot(photos)
    real = changes.apply_change

    def take_the_name(change):
        if change.source.name == "b.png":
            make_image(change.target, "yellow")
        return real(change)

    monkeypatch.setattr(changes, "apply_change", take_the_name)
    apply_rows(run, work, proposed)

    after = snapshot(photos)
    assert after["b.png"] == before["b.png"]
    assert after["plain-green-square__64x48.png"] not in before.values()
    assert "Applied: 2 | Skipped: 1" in capsys.readouterr().out
