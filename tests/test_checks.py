"""An edited CSV is checked from start to end before any photo changes."""

import csv
import os

import pytest
from helpers import apply_rows, make_image, snapshot, write_rows

from dubframe import checks
from dubframe.checks import check_csv, name_problem

on_windows = pytest.mark.skipif(os.name != "nt", reason="only Windows works this way")


@pytest.fixture
def refused(run, photos, work, proposed, caplog):
    """Apply rows that must be refused. Returns what was said, once nothing has changed."""

    def _refused(rows=proposed, *flags, **options):
        before = snapshot(photos)
        caplog.clear()
        assert apply_rows(run, work, rows, *flags, **options) == 2
        assert snapshot(photos) == before
        assert not (work / "rename_log.db").exists()
        return [record.getMessage() for record in caplog.records]

    return _refused


BAD_ROWS = {
    "blank name": ("proposed_name", "", "the new name is blank"),
    "folder": ("proposed_name", "sub/x.png", "holds a folder"),
    "windows folder": ("proposed_name", "sub\\x.png", "holds a folder"),
    "parent folder": ("proposed_name", "../x.png", "holds a folder"),
    "drive": ("proposed_name", "C:x.png", "holds a folder"),
    "changed extension": ("proposed_name", "a.exe", "must keep the extension .png"),
    "no extension": ("proposed_name", "a", "must keep the extension .png"),
    "colon": ("proposed_name", "10:30.png", "holds ':'"),
    "question mark": ("proposed_name", "what?.png", "holds '?'"),
    "line break": ("proposed_name", "a\nb.png", r"holds '\n'"),
    "device name": ("proposed_name", "con.png", "Windows keeps for itself"),
    "last dot": ("proposed_name", "a.png.", "ends in a dot"),
    "too long": ("proposed_name", "x" * 252 + ".png", "too long"),
    "missing photo": ("source_path", "gone.png", "there is no photo at gone.png"),
    "blank photo": ("source_path", " ", "source_path is blank"),
    "typing error in status": ("status", "redy", 'the status "redy" isn\'t known'),
    "blank status": ("status", "", "the status is blank"),
}


@pytest.mark.parametrize(("column", "value", "said"), BAD_ROWS.values(), ids=BAD_ROWS)
def test_one_bad_row_stops_the_run(refused, proposed, column, value, said):
    proposed[1][column] = value
    row, summary = refused()
    assert row.startswith("Row 3: ") and said in row
    assert "No photo was changed, because 1 of the rows" in summary
    assert "--skip-bad-rows" in summary


def test_every_problem_is_listed_with_its_row(refused, proposed):
    proposed[0].update(source_path="gone.png", proposed_name="x.exe")
    proposed[2]["proposed_name"] = ""
    *rows, summary = refused()
    assert [row.split(":")[0] for row in rows] == ["Row 2", "Row 2", "Row 4"]
    assert "because 2 of the rows" in summary


def test_rows_are_numbered_as_a_spreadsheet_shows_them(run, work, photos, proposed, caplog):
    proposed[0]["caption"] = "two\nlines"
    proposed[1]["proposed_name"] = ""
    write_rows(work / "edited.csv", proposed)
    text = (work / "edited.csv").read_bytes()
    heading, rest = text.split(b"\r\n", 1)
    (work / "edited.csv").write_bytes(heading + b"\r\n\r\n,,,,,,\r\n" + rest)

    assert run("--apply-csv", work / "edited.csv") == 2
    assert caplog.records[0].getMessage() == "Row 5: the new name is blank"


def test_bad_rows_can_be_left_out(run, photos, work, proposed, capsys, caplog):
    before = snapshot(photos)
    proposed[1]["proposed_name"] = "a.exe"

    assert apply_rows(run, work, proposed, "--skip-bad-rows") == 0

    after = snapshot(photos)
    assert after["b.png"] == before["b.png"]
    assert after["plain-red-square__64x48.png"] == before["a.png"]
    assert after["plain-blue-square__64x48.png"] == before["c.png"]
    assert "Row 3: a.exe must keep the extension .png" in caplog.text
    assert "Applied: 2 | Skipped: 1" in capsys.readouterr().out


def test_skip_bad_rows_only_goes_with_a_csv(run, photos):
    with pytest.raises(SystemExit) as stopped:
        run("--input", photos, "--apply", "--skip-bad-rows")
    assert stopped.value.code == 2


def test_taken_and_repeated_names_are_refused(run, refused, photos, work, proposed, capsys):
    make_image(photos / "taken.png", "yellow")
    proposed[0]["proposed_name"] = "taken.png"
    proposed[1]["proposed_name"] = "same.png"
    proposed[2]["proposed_name"] = "SAME.png"
    taken, repeated, _ = refused()
    assert taken.startswith("Row 2: taken.png already exists")
    assert repeated == "Row 4: row 3 has the name SAME.png already"

    before = snapshot(photos)
    assert apply_rows(run, work, proposed, "--skip-bad-rows") == 0
    after = snapshot(photos)
    assert sorted(after.values()) == sorted(before.values())
    assert after["taken.png"] == before["taken.png"]
    assert after["same.png"] == before["b.png"]
    assert "Applied: 1 | Skipped: 2" in capsys.readouterr().out


def test_one_photo_in_two_rows_is_refused(refused, proposed, photos):
    proposed[1]["source_path"] = str(photos / ".." / "photos" / "a.png")
    assert refused()[0] == "Row 3: the same photo is in row 2 already"


def test_names_passed_from_photo_to_photo_work_in_any_order(run, photos, work, proposed):
    before = snapshot(photos)
    for row, name in zip(proposed, ("b.png", "c.png", "d.png"), strict=True):
        row["proposed_name"] = name

    assert apply_rows(run, work, proposed) == 0
    after = snapshot(photos)
    assert after == {"b.png": before["a.png"], "c.png": before["b.png"], "d.png": before["c.png"]}

    assert run("--undo", work / "rename_log.json") == 0
    assert snapshot(photos) == before


def test_a_long_chain_is_quick(photos, work):
    count = 3000
    for number in range(count):
        (photos / f"{number}.png").touch()
    rows = [
        {
            "source_path": photos / f"{number}.png",
            "proposed_name": f"{number + 1}.png",
            "status": "ready",
        }
        for number in range(count)
    ]
    write_rows(work / "edited.csv", rows)

    checked = check_csv(work / "edited.csv")

    assert not checked.problems
    assert [p.new_name for p in checked.ready] == [f"{n}.png" for n in range(count, 0, -1)]


def test_names_passed_in_a_circle_are_refused(refused, proposed):
    proposed[0]["proposed_name"] = "b.png"
    proposed[1]["proposed_name"] = "a.png"
    proposed[2]["proposed_name"] = "d.png"
    *rows, _ = refused()
    assert rows == [
        f"Row {row}: rows 2, 3 trade names. Give one a new name first" for row in (2, 3)
    ]


def test_a_name_held_by_a_bad_row_is_not_free(run, refused, photos, work, proposed):
    """a wants b's name, b wants c's, and c can't go. Skipping c must leave all three alone."""
    make_image(photos / "taken.png", "yellow")
    for row, name in zip(proposed, ("b.png", "c.png", "taken.png"), strict=True):
        row["proposed_name"] = name
    *rows, _ = refused()
    assert rows[0] == "Row 2: b.png isn't free, because row 3 has a problem"
    assert rows[1] == "Row 3: c.png isn't free, because row 4 has a problem"
    assert rows[2].startswith("Row 4: taken.png already exists")

    before = snapshot(photos)
    apply_rows(run, work, proposed, "--skip-bad-rows")
    assert snapshot(photos) == before


def test_a_name_held_by_a_photo_with_a_bad_name_points_at_its_row(refused, proposed):
    proposed[0]["proposed_name"] = "b.png"
    proposed[1]["proposed_name"] = "b.exe"
    assert refused()[0] == "Row 2: b.png isn't free, because row 3 has a problem"


def test_a_photo_that_keeps_its_name_is_fine(run, photos, work, proposed, capsys):
    before = snapshot(photos)
    proposed[0]["proposed_name"] = "a.png"

    assert apply_rows(run, work, proposed) == 0

    assert snapshot(photos)["a.png"] == before["a.png"]
    assert "Applied: 2 | Skipped: 0" in capsys.readouterr().out


def test_rows_that_are_not_ready_are_not_checked(run, work, proposed, capsys):
    for row, status in zip(proposed, ("error", "Same-Name ", "skipped"), strict=True):
        row.update(status=status, source_path="gone.png", proposed_name="a/b")
    assert apply_rows(run, work, proposed) == 0
    assert "There was nothing to apply." in capsys.readouterr().out


@pytest.mark.parametrize("missing", ["source_path", "proposed_name", "status"])
def test_missing_column_is_reported(refused, proposed, missing):
    fields = [name for name in proposed[0] if name != missing]
    (said,) = refused(proposed, fields=fields)
    assert f"no column named {missing}" in said and "No photo was changed" in said


def test_a_column_that_is_there_twice_is_reported(refused, work, run, proposed, caplog):
    with (work / "edited.csv").open("w", newline="", encoding="utf-8") as handle:
        csv.writer(handle).writerow(["source_path", "status", "proposed_name", "proposed_name"])
    assert run("--apply-csv", work / "edited.csv") == 2
    assert "more than one column named proposed_name" in caplog.text


@pytest.mark.parametrize(
    ("contents", "said"),
    [
        (b"", "is empty"),
        (b"source_path;proposed_name;status\r\n", "commas between them"),
        ("source_path,proposed_name,status\r\né.png,é.png,ready".encode("cp1252"), "CSV UTF-8"),
        ("source_path,proposed_name,status".encode("utf-16"), "CSV UTF-8"),
        (b"source_path,proposed_name,status\r\n" + b"x" * 200_000, "field larger"),
    ],
    ids=["empty", "semicolons", "old Excel type", "unicode text", "not a CSV"],
)
def test_a_file_that_is_no_proposals_csv_is_reported(run, work, caplog, contents, said):
    (work / "edited.csv").write_bytes(contents)
    assert run("--apply-csv", work / "edited.csv") == 2
    assert said in caplog.text and "No photo was changed" in caplog.text


def test_a_folder_instead_of_a_csv_is_reported(run, photos, caplog):
    assert run("--apply-csv", photos) == 2
    assert "can't be read" in caplog.text


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig"])
def test_accents_survive_with_and_without_the_excel_mark(run, photos, work, proposed, encoding):
    proposed[0]["proposed_name"] = "été à Québec.png"
    assert apply_rows(run, work, proposed, encoding=encoding) == 0
    assert "été à Québec.png" in snapshot(photos)


def test_a_comma_without_quotes_is_reported(run, work, photos, proposed, caplog):
    before = snapshot(photos)
    write_rows(work / "edited.csv", proposed)
    text = (work / "edited.csv").read_text(encoding="utf-8")
    text = text.replace("plain-green-square", "green, plain-square")
    (work / "edited.csv").write_text(text, encoding="utf-8", newline="")

    assert run("--apply-csv", work / "edited.csv") == 2
    assert "Row 3: it has more cells than there are columns" in caplog.text
    assert snapshot(photos) == before


def test_a_csv_made_from_a_relative_folder_works_from_anywhere(run, photos, work, monkeypatch):
    make_image(photos / "a.png")
    run("--input", "photos")
    elsewhere = work / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)

    assert run("--apply-csv", work / "proposals.csv") == 0
    assert list(snapshot(photos)) == ["plain-red-square__64x48.png"]


@pytest.mark.parametrize(
    "name", ["my photo.PNG", "a.b.png", "console.png", "com10.png", "été 写真 🌻.png", ".x.png"]
)
def test_ordinary_names_are_accepted(name):
    assert name_problem(name, ".png") == ""


@pytest.mark.parametrize("name", ["NUL.png", "aux.tar.png", "Lpt1.png", "com¹.png", "con .png"])
def test_every_device_name_is_refused(name):
    assert "Windows keeps for itself" in name_problem(name, ".png")


def test_copies_are_checked_against_the_output_folder(work, photos):
    for name in ("one/a.png", "two/a.png", "b.png"):
        make_image(photos / name)
    make_image(work / "out" / "taken.png")
    rows = [
        {"source_path": photos / source, "proposed_name": name, "status": "ready"}
        for source, name in (
            ("one/a.png", "same.png"),
            ("two/a.png", "same.png"),
            ("b.png", "taken.png"),
            ("b.png", "b.png"),
        )
    ]
    write_rows(work / "edited.csv", rows)

    assert not check_csv(work / "edited.csv").problems[1:], "only b.png is there twice"
    checked = check_csv(work / "edited.csv", work / "out")

    assert [number for number, _ in checked.problems] == [3, 4]
    assert [proposal.new_name for proposal in checked.ready] == ["same.png", "b.png"]


@on_windows
def test_only_the_case_of_a_name_can_change(run, photos, work, proposed):
    before = snapshot(photos)
    proposed[0]["proposed_name"] = "A.PNG"

    assert apply_rows(run, work, proposed[:1]) == 0
    assert "A.PNG" in snapshot(photos)

    assert run("--undo", work / "rename_log.json") == 0
    assert snapshot(photos) == before


@on_windows
def test_paths_too_long_for_this_windows_are_refused(refused, proposed, monkeypatch, photos):
    room = checks.LONGEST_OLD_WINDOWS_PATH - len(str(photos)) - len("\\.png")
    if not 0 < room < 250:
        pytest.skip("the test folder's own path has the wrong length")
    fits = photos / ("x" * room + ".png")
    monkeypatch.setattr(checks, "long_paths_allowed", lambda: False)

    assert not checks.path_is_too_long(fits)
    proposed[0]["proposed_name"] = "x" + fits.name
    assert "longer than this Windows allows" in refused()[0]


@on_windows
def test_windows_is_asked_whether_long_paths_work(photos):
    try:
        (photos / ("x" * 200)).mkdir()
        (photos / ("x" * 200) / ("y" * 200)).touch()
        worked = True
    except OSError:
        worked = False
    assert checks.long_paths_allowed() is worked
