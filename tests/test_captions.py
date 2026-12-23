"""Captions are reused when they still fit the photo, and only then."""

import json

import transformers
from helpers import known_fault, make_image, read_rows


def caption_of_first(work):
    return read_rows(work / "proposals.csv")[0]["caption"]


def test_second_run_reuses_captions(run, photos):
    make_image(photos / "a.png")
    run("--input", photos)
    assert len(transformers.calls) == 1

    run("--input", photos)

    assert len(transformers.calls) == 1


def test_ctrl_c_saves_progress_and_the_next_run_resumes(run, photos, work, stop_after):
    for index in range(12):
        make_image(photos / f"{index:02}.png", size=(64 + index, 48))
    stop_after(5)

    run("--input", photos)

    saved = json.loads((work / ".caption_checkpoint.json").read_text(encoding="utf-8"))
    assert len(saved) == 5
    assert len(transformers.calls) == 5

    transformers.reset()
    stop_after(None)
    run("--input", photos)
    assert len(transformers.calls) == 7
    assert len(read_rows(work / "proposals.csv")) == 12


def test_damaged_checkpoint_starts_fresh(run, photos, work):
    make_image(photos / "a.png")
    (work / ".caption_checkpoint.json").write_text("{", encoding="utf-8")

    assert run("--input", photos) == 0

    assert caption_of_first(work) == "plain red square"


@known_fault(8, "a new photo under an old name gets the old caption")
def test_replaced_photo_is_captioned_again(run, photos, work):
    make_image(photos / "IMG_1.png", "red")
    run("--input", photos)
    make_image(photos / "IMG_1.png", "blue")

    run("--input", photos)

    assert caption_of_first(work) == "plain blue square"


@known_fault(8, "a new prompt keeps the old captions")
def test_new_prompt_is_captioned_again(run, photos):
    make_image(photos / "a.png")
    run("--input", photos)

    run("--input", photos, "--prompt", "Name the colour")

    assert len(transformers.calls) == 2


@known_fault(8, "a new model keeps the old captions")
def test_new_model_is_captioned_again(run, photos):
    make_image(photos / "a.png")
    run("--input", photos)

    run("--input", photos, "--model", "another/model")

    assert len(transformers.calls) == 2


@known_fault(8, "a moved photo is captioned again")
def test_moved_photo_keeps_its_caption(run, photos):
    make_image(photos / "a.png")
    run("--input", photos)
    (photos / "a.png").rename(photos / "z.png")

    run("--input", photos)

    assert len(transformers.calls) == 1
