"""Copy mode leaves the originals exactly as they were."""

import pytest
from helpers import known_fault, make_image, snapshot

from dubframe.changes import execute_renames
from dubframe.proposals import Proposal


def test_copies_are_renamed_and_originals_untouched(run, photos, work):
    make_image(photos / "a.png")
    before = snapshot(photos)

    assert run("--input", photos, "--copy", "--output-dir", work / "out") == 0

    assert snapshot(photos) == before
    assert snapshot(work / "out") == {"plain-red-square__64x48.png": before["a.png"]}


@pytest.mark.parametrize("first", ["0.png", "z.png"])
def test_photos_with_the_right_name_are_copied_too(run, photos, work, first):
    right = "plain-red-square__64x48.png"
    for number, name in enumerate((first, f"one/{right}", f"two/{right}")):
        make_image(photos / name, dpi=(100 + number, 100))
    before = snapshot(photos)

    run("--input", photos, "--recursive", "--copy", "--output-dir", work / "out")

    copies = snapshot(work / "out")
    assert sorted(copies.values()) == sorted(before.values())
    assert sorted(copies) == [right, right.replace(".", "__2."), right.replace(".", "__3.")]


def test_a_photo_with_the_right_name_keeps_it_in_the_output_folder(run, photos, work):
    make_image(photos / "plain-red-square__64x48__7.png")
    run("--input", photos, "--copy", "--output-dir", work / "out")
    assert list(snapshot(work / "out")) == ["plain-red-square__64x48__7.png"]


def test_copy_never_overwrites_an_earlier_copy(run, photos, work):
    make_image(photos / "a.png", "red")
    taken = make_image(work / "out" / "plain-red-square__64x48.png", "blue")
    taken_bytes = taken.read_bytes()

    run("--input", photos, "--copy", "--output-dir", work / "out")

    assert taken.read_bytes() == taken_bytes


def test_copy_needs_an_output_folder(run, photos):
    with pytest.raises(SystemExit) as stopped:
        run("--input", photos, "--copy")
    assert stopped.value.code == 2


@pytest.mark.parametrize("name", ["../escaped.png", "..\\escaped.png", "C:escaped.png", ".."])
def test_copies_stay_inside_the_output_folder(work, photos, name):
    good, bad = (
        Proposal(str(make_image(photos / file)), "", "", 0, 0, 0, new_name, "ready")
        for file, new_name in (("a.png", "fine.png"), ("b.png", name))
    )
    before = snapshot(work)

    with pytest.raises(ValueError, match="not a plain file name"):
        execute_renames([good, bad], work / "log.json", True, work / "out")

    assert snapshot(work) == before


def test_the_longest_possible_name_can_be_copied(work, photos):
    name = "\U0001f33b" * 62 + "abc.png"  # 255 bytes, the most Linux allows
    row = Proposal(str(make_image(photos / "a.png")), "", "", 0, 0, 0, name, "ready")

    assert execute_renames([row], work / "log.json", True, work / "out") == (1, 0)


@known_fault(11, "the GUI sends --copy with --apply-csv, which is refused", raises=SystemExit)
def test_reviewed_csv_can_be_copied(run, photos, work):
    make_image(photos / "a.png")
    before = snapshot(photos)
    run("--input", photos)

    run("--apply-csv", work / "proposals.csv", "--copy", "--output-dir", work / "out")

    assert snapshot(photos) == before
    assert len(snapshot(work / "out")) == 1
