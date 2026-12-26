"""A dry run proposes names and changes nothing."""

from pathlib import Path

import pytest
from helpers import make_image, read_rows, snapshot, write_rows
from PIL import Image

from dubframe.engine import strip_thinking_tokens
from dubframe.names import build_stem, has_right_name, validate_caption
from dubframe.pipeline import IMAGE_EXTENSIONS
from dubframe.proposals import CSV_FIELDS

FORMATS = {
    ".jpg": "JPEG",
    ".jpeg": "JPEG",
    ".jfif": "JPEG",
    ".png": "PNG",
    ".webp": "WEBP",
    ".bmp": "BMP",
    ".gif": "GIF",
    ".tif": "TIFF",
    ".tiff": "TIFF",
}


def test_dry_run_changes_no_photo_and_writes_the_csv(run, photos, work):
    make_image(photos / "a.png", "red")
    make_image(photos / "b.jpg", "green", size=(80, 60))
    before = snapshot(photos)

    assert run("--input", photos) == 0

    assert snapshot(photos) == before
    rows = read_rows(work / "proposals.csv")
    assert list(rows[0]) == CSV_FIELDS
    assert (work / "proposals.csv").read_bytes().startswith(b"\xef\xbb\xbf"), "Excel needs this"
    assert rows[0]["source_path"] == str(photos / "a.png")
    assert [(row["proposed_name"], row["status"]) for row in rows] == [
        ("plain-red-square__64x48.png", "ready"),
        ("plain-green-square__80x60.jpg", "ready"),
    ]
    assert not (work / "rename_log.json").exists()


def test_every_supported_type_gets_a_proposal(run, photos, work):
    assert set(FORMATS) == IMAGE_EXTENSIONS
    for suffix, image_format in FORMATS.items():
        make_image(photos / f"photo{suffix[1:]}{suffix.upper()}", format=image_format)

    run("--input", photos)

    rows = read_rows(work / "proposals.csv")
    assert {row["status"] for row in rows} == {"ready"}
    assert sorted(row["proposed_name"].rpartition(".")[2] for row in rows) == sorted(
        suffix[1:] for suffix in FORMATS
    )


def test_identical_captions_get_different_names(run, photos, work):
    for name in ("a.png", "b.png", "c.png"):
        make_image(photos / name)

    run("--input", photos)

    names = [row["proposed_name"] for row in read_rows(work / "proposals.csv")]
    assert names == [
        "plain-red-square__64x48.png",
        "plain-red-square__64x48__2.png",
        "plain-red-square__64x48__3.png",
    ]


def test_dimensions_follow_the_exif_rotation(run, photos, work):
    exif = Image.Exif()
    exif[0x0112] = 6  # turned a quarter
    make_image(photos / "sideways.jpg", size=(64, 48), exif=exif)

    run("--input", photos)

    assert read_rows(work / "proposals.csv")[0]["proposed_name"].endswith("__48x64.jpg")


def test_corrupt_photo_is_reported_and_left_alone(run, photos, work):
    (photos / "bad.png").write_bytes(b"not a picture")
    make_image(photos / "good.png")
    bad_bytes = (photos / "bad.png").read_bytes()

    run("--input", photos, "--apply")

    statuses = {row["proposed_name"]: row["status"] for row in read_rows(work / "proposals.csv")}
    assert statuses == {"bad.png": "error", "plain-red-square__64x48.png": "ready"}
    assert (photos / "bad.png").read_bytes() == bad_bytes


def test_subfolders_are_only_read_when_asked(run, photos, work):
    make_image(photos / "top.png")
    make_image(photos / "sub" / "deep.png")

    run("--input", photos)
    assert len(read_rows(work / "proposals.csv")) == 1

    run("--input", photos, "--recursive")
    assert len(read_rows(work / "proposals.csv")) == 2


def test_limit_and_size_options(run, photos, work):
    for name in ("a.png", "b.png"):
        make_image(photos / name)

    run("--input", photos, "--limit", 1, "--include-filesize")

    rows = read_rows(work / "proposals.csv")
    assert [row["proposed_name"] for row in rows] == ["plain-red-square__64x48__0.0mb.png"]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("This image showing a red tractor.", "a red tractor"),
        ("<think>hmm</think>A photo of two dogs", "two dogs"),
        ("tractor", "unlabeled-image"),
        ("", "unlabeled-image"),
        (" ".join(["word"] * 30), " ".join(["word"] * 10)),
    ],
)
def test_caption_cleanup(raw, expected):
    raw = strip_thinking_tokens(raw)
    assert validate_caption(raw) == expected


def test_long_captions_are_cut_to_the_limit():
    stem = build_stem("word " * 40, 10, 20, 0, False, 30)
    slug, _, size = stem.partition("__")
    assert len(slug) <= 30
    assert size == "10x20"


def test_missing_input_folder_is_an_error(run, work):
    assert run("--input", work / "nowhere") == 2


def test_dry_run_keeps_every_edited_csv(run, photos, work, capsys):
    make_image(photos / "a.png")
    run("--input", photos)
    fresh = (work / "proposals.csv").read_bytes()
    for number in (1, 2):
        rows = read_rows(work / "proposals.csv")
        rows[0]["proposed_name"] = f"an-hour-of-edits-{number}.png"
        write_rows(work / "proposals.csv", rows)
        edited = (work / "proposals.csv").read_bytes()

        assert run("--input", photos) == 0

        kept = work / f"proposals.old-{number}.csv"
        assert kept.read_bytes() == edited
        assert str(kept.name) in capsys.readouterr().out
        assert (work / "proposals.csv").read_bytes() == fresh


def test_dry_run_leaves_no_copies_of_an_unedited_csv(run, photos, work):
    make_image(photos / "a.png")
    run("--input", photos)
    before = snapshot(work)

    run("--input", photos)

    assert snapshot(work) == before


def test_a_csv_that_cannot_be_written_stops_before_renaming(run, photos, work, monkeypatch, caplog):
    make_image(photos / "a.png")
    write_rows(work / "proposals.csv", [{"note": "open in Excel"}])
    before = snapshot(work)

    def locked(*_):
        raise PermissionError(13, "used by another program")

    monkeypatch.setattr(Path, "rename", locked)
    assert run("--input", photos, "--apply") == 2

    assert "used by another program" in caplog.text
    after = snapshot(work)
    assert {name: after.get(name) for name in before} == before
    assert not list(work.glob(".*dubframe-part"))


RIGHT_NAMES = [
    "plain-red-square__64x48.png",
    "plain-red-square__64x48__2.png",
    "plain-red-square__64x48__10.png",
    "Plain-Red-Square__64x48.PNG",
]


@pytest.mark.parametrize("name", RIGHT_NAMES)
def test_correctly_named_photo_is_left_alone(run, photos, work, name, capsys):
    make_image(photos / name, format="PNG")
    before = snapshot(photos)

    assert run("--input", photos, "--apply") == 0

    (row,) = read_rows(work / "proposals.csv")
    assert (row["proposed_name"], row["status"]) == (name, "same-name")
    assert snapshot(photos) == before
    said = capsys.readouterr().out
    assert "Ready: 0 | Already right: 1 | Errors: 0 | Total: 1" in said
    assert "Renamed: 0 | Skipped: 0" in said
    assert not (work / "rename_log.db").exists()


@pytest.mark.parametrize(
    "name",
    [
        "plain-red-square__64x48__1.png",
        "plain-red-square__64x48__02.png",
        "plain-red-square__64x48-copy.png",
        "my-plain-red-square__64x48.png",
        "plain-red-square__48x64.png",
        "plain-red-square__64x48.png.png",
    ],
)
def test_nearly_right_names_are_still_corrected(run, photos, work, name):
    make_image(photos / name)
    run("--input", photos)
    (row,) = read_rows(work / "proposals.csv")
    assert (row["proposed_name"], row["status"]) == ("plain-red-square__64x48.png", "ready")


def test_a_dot_in_the_size_is_only_a_dot():
    assert has_right_name(Path("barn__9x9__3.4mb.jpg"), "barn__9x9__3.4mb")
    assert not has_right_name(Path("barn__9x9__3x4mb.jpg"), "barn__9x9__3.4mb")


def test_a_second_run_changes_nothing(run, photos, work):
    for name in ("a.png", "b.png", "c.png", "sub/d.png", "sub/e.png"):
        make_image(photos / name)
    make_image(photos / "f.JPG", "green")
    assert run("--input", photos, "--recursive", "--apply") == 0
    after_first = snapshot(photos)
    assert len([name for name in after_first if "plain-" in name]) == 6

    assert run("--input", photos, "--recursive", "--apply") == 0

    assert snapshot(photos) == after_first
    assert {row["status"] for row in read_rows(work / "proposals.csv")} == {"same-name"}


def test_a_new_photo_gets_the_next_free_number(run, photos, work):
    make_image(photos / "a-new.png")
    make_image(photos / "plain-red-square__64x48.png")
    make_image(photos / "plain-red-square__64x48__2.png")
    run("--input", photos)
    names = {row["source_path"]: row["proposed_name"] for row in read_rows(work / "proposals.csv")}
    assert names[str(photos / "a-new.png")] == "plain-red-square__64x48__3.png"
