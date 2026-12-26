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


@known_fault(6, "a name with ../ writes outside the output folder")
def test_copies_stay_inside_the_output_folder(work, photos):
    source = make_image(photos / "a.png")
    row = Proposal(str(source), "", "", 0, 0, 0, "../escaped.png", "ready")

    execute_renames([row], work / "log.json", True, work / "out")

    assert not (work / "escaped.png").exists()


@known_fault(11, "the GUI sends --copy with --apply-csv, which is refused", raises=SystemExit)
def test_reviewed_csv_can_be_copied(run, photos, work):
    make_image(photos / "a.png")
    before = snapshot(photos)
    run("--input", photos)

    run("--apply-csv", work / "proposals.csv", "--copy", "--output-dir", work / "out")

    assert snapshot(photos) == before
    assert len(snapshot(work / "out")) == 1
