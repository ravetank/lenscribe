"""Captions are reused when they still fit the photo and the settings, and only then."""

import json
import sqlite3
import subprocess
import sys
import textwrap

import pytest
import transformers
from helpers import make_image, read_rows, snapshot
from PIL import Image

from dubframe import captions
from dubframe.captions import Captions, fingerprint


@pytest.fixture(params=["server", "transformers"])
def engine_name(request):
    return request.param


def finished():
    """How many captions are kept."""
    with sqlite3.connect(captions.default_path()) as db:
        ((count,),) = db.execute("SELECT count(*) FROM captions").fetchall()
    db.close()
    return count


def caption_of_first(work):
    return read_rows(work / "proposals.csv")[0]["caption"]


def test_second_run_reuses_captions(run, photos):
    make_image(photos / "a.png")
    run("--input", photos)
    assert len(transformers.calls) == 1

    run("--input", photos)

    assert len(transformers.calls) == 1


def test_ctrl_c_keeps_what_is_done_and_the_next_run_does_the_rest(
    run, photos, work, server, stop_after
):
    for index in range(20):
        make_image(photos / f"{index:02}.png", size=(64 + index, 48))
    stop_after(5)

    assert run("--input", photos) == 130

    kept = finished()
    assert 1 <= kept < 20
    assert len(read_rows(work / "proposals.csv")) == kept

    server.wait_until_idle()
    transformers.reset()
    stop_after(None)
    run("--input", photos)
    assert len(transformers.calls) == 20 - kept
    assert len(read_rows(work / "proposals.csv")) == 20


def test_a_killed_run_keeps_every_finished_caption(tmp_path):
    """The process dies without any chance to tidy up."""
    script = f"""
        import os
        from pathlib import Path
        from dubframe.captions import Captions
        store = Captions(Path({str(tmp_path / "c.db")!r}), {{"model": "m"}})
        for number in range(7):
            store.save(str(number), f"caption {{number}}")
        os._exit(1)
    """
    subprocess.run([sys.executable, "-c", textwrap.dedent(script)], check=False)
    with Captions(tmp_path / "c.db", {"model": "m"}) as store:
        assert store.known == {str(number): f"caption {number}" for number in range(7)}


def test_replaced_photo_is_captioned_again(run, photos, work):
    make_image(photos / "IMG_1.png", "red")
    run("--input", photos)
    make_image(photos / "IMG_1.png", "blue")

    run("--input", photos)

    assert caption_of_first(work) == "plain blue square"


@pytest.mark.parametrize(
    "option",
    [
        ("--prompt", "Name the colour"),
        ("--model", "another/model"),
        ("--max-pixels", "500000"),
        ("--max-new-tokens", "64"),
    ],
    ids=lambda option: option[0],
)
def test_a_new_setting_means_new_captions(run, photos, server, option):
    server.offers = ["Qwen3.5-9B-Q8_0", "another/model"]
    make_image(photos / "a.png")
    run("--input", photos)

    run("--input", photos, *option)
    assert len(transformers.calls) == 2

    run("--input", photos, *option)
    run("--input", photos)
    assert len(transformers.calls) == 2, "both sets of captions must be kept"


def test_settings_that_only_shape_the_name_keep_the_captions(run, photos, work):
    make_image(photos / "a.png")
    run("--input", photos)
    run("--input", photos, "--max-slug-length", "9", "--include-filesize", "--recursive")
    assert len(transformers.calls) == 1
    assert read_rows(work / "proposals.csv")[0]["proposed_name"] == "plain-red__64x48__0.0mb.png"


def test_renamed_and_moved_photos_keep_their_captions(run, photos, work, monkeypatch):
    make_image(photos / "a.png")
    run("--input", photos)
    elsewhere = work / "somewhere" / "else"
    elsewhere.mkdir(parents=True)
    (photos / "a.png").rename(elsewhere / "z.png")
    monkeypatch.chdir(elsewhere)

    run("--input", ".")

    assert len(transformers.calls) == 1
    assert caption_of_first(elsewhere) == "plain red square"


def test_identical_photos_are_captioned_once(run, photos, work):
    for name in ("a.png", "b.png", "c.png"):
        make_image(photos / name)
    make_image(photos / "d.png", "blue")

    run("--input", photos)

    assert sorted(transformers.calls) == ["plain blue square", "plain red square"]
    assert len({row["proposed_name"] for row in read_rows(work / "proposals.csv")}) == 4


@pytest.mark.parametrize("orientation", range(1, 9))
def test_a_reused_caption_gives_the_same_size(run, photos, work, orientation):
    exif = Image.Exif()
    exif[0x0112] = orientation
    make_image(photos / "a.jpg", exif=exif)
    run("--input", photos)
    first = read_rows(work / "proposals.csv")

    run("--input", photos)

    assert len(transformers.calls) == 1
    assert read_rows(work / "proposals.csv") == first
    assert first[0]["width"] == ("48" if orientation > 4 else "64")


@pytest.mark.parametrize("contents", ['{"C:/photos/a.png": "a wrong caption"}', "{"])
def test_captions_of_earlier_versions_are_set_aside_once(run, photos, work, contents, caplog):
    make_image(photos / "a.png")
    old = work / ".caption_checkpoint.json"
    for folder in (work, photos):
        (folder / old.name).write_text(contents, encoding="utf-8")

    assert run("--input", photos) == 0

    assert caption_of_first(work) == "plain red square"
    for folder in (work, photos):
        assert not (folder / old.name).exists()
        kept = folder / ".caption_checkpoint.old-format.json"
        assert kept.read_text(encoding="utf-8") == contents
        assert str(kept) in caplog.text
    caplog.clear()
    run("--input", photos)
    assert "set aside" not in caplog.text


def test_a_chosen_file_that_holds_old_captions_is_set_aside_too(run, photos, work):
    make_image(photos / "a.png")
    chosen = work / "mine.json"
    chosen.write_text("{}", encoding="utf-8")
    assert run("--input", photos, "--checkpoint", chosen) == 0
    assert (work / "mine.old-format.json").read_text(encoding="utf-8") == "{}"
    assert not captions.default_path().exists()
    assert Captions(chosen, {}).db


def test_a_damaged_file_is_set_aside_and_replaced(run, photos, caplog):
    make_image(photos / "a.png")
    run("--input", photos)
    path = captions.default_path()
    damaged = path.read_bytes()[:100] + b"\xff" * 5000
    path.write_bytes(damaged)

    assert run("--input", photos) == 0

    assert path.with_suffix(".damaged.db").read_bytes() == damaged
    assert "was damaged" in caplog.text
    assert len(transformers.calls) == 2


def other_database(path):
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE theirs (x)")
    db.close()


def newer_captions(path):
    Captions(path, {}).db.close()
    with sqlite3.connect(path) as db:
        db.execute("PRAGMA user_version = 99")
    db.close()


@pytest.mark.parametrize(
    ("make", "said"),
    [
        (lambda path: make_image(path, format="PNG"), "isn't a captions file"),
        (other_database, "belongs to another program"),
        (newer_captions, "newer Dubframe"),
        (lambda path: path.mkdir(), "can't be"),
    ],
    ids=["a photo", "another database", "newer version", "a folder"],
)
def test_a_file_that_is_not_ours_is_never_touched(run, photos, work, caplog, make, said):
    make_image(photos / "a.png")
    chosen = work / "chosen"
    make(chosen)
    before = snapshot(work)

    assert run("--input", photos, "--checkpoint", chosen, "--apply") == 2

    assert said in caplog.text and "No photo was changed" in caplog.text
    assert snapshot(work) == before


def test_a_full_disk_does_not_stop_the_run(run, photos, work, caplog, monkeypatch):
    for name, colour in (("a.png", "red"), ("b.png", "blue")):
        make_image(photos / name, colour)
    prepare = Captions._number_of

    def then_fill_the_disk(self, settings):
        number = prepare(self, settings)
        self.db.execute("PRAGMA query_only = ON")
        return number

    monkeypatch.setattr(Captions, "_number_of", then_fill_the_disk)
    assert run("--input", photos) == 0

    assert caplog.text.count("can't be kept for the next run") == 1
    assert len(read_rows(work / "proposals.csv")) == 2


def test_two_runs_can_save_at_the_same_time(tmp_path):
    path = tmp_path / "c.db"
    with Captions(path, {"model": "m"}) as first, Captions(path, {"model": "m"}) as second:
        for number in range(20):
            first.save(f"a{number}", "one")
            second.save(f"b{number}", "two")
    with Captions(path, {"model": "m"}) as store:
        assert len(store.known) == 40


def test_the_settings_can_be_read_back(run, photos):
    make_image(photos / "a.png")
    run("--input", photos, "--prompt", "Quel été ?")
    with sqlite3.connect(captions.default_path()) as db:
        ((described,),) = db.execute("SELECT described FROM settings").fetchall()
        ((photo, caption),) = db.execute("SELECT photo, caption FROM captions").fetchall()
    db.close()
    assert json.loads(described)["prompt"].startswith("Quel été ?")
    assert (photo, caption) == (fingerprint(photos / "a.png"), "plain red square")
