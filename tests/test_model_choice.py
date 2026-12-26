"""Another model for any run, and never a caption from a model that wasn't asked for."""

import signal
import threading
import time

import pytest
import transformers
from helpers import make_image, read_rows, snapshot

from dubframe import shutdown
from dubframe.engine import DEFAULT_MODEL
from dubframe.model_server import ModelServer, Offer, mark_loaded, matching

GGUF = ["Qwen3.5-4B-Q4_K_M", "Qwen3.5-9B-Q8_0", "Other-9B-Q8_0"]
# As TabbyAPI lists them, by where they are in its folder. Two of the folders share a name.
EXL3 = ["Qwen3.5-9B-exl3/8.0bpw", "Qwen3.5-9B-exl3/4.0bpw", "Other-9B-exl3/4.0bpw", "Plain-3B"]


@pytest.fixture(autouse=True)
def _no_waiting(monkeypatch):
    monkeypatch.setattr("dubframe.server_engine.RETRY_AFTER", (0.01, 0.02, 0.05))
    monkeypatch.delenv("DUBFRAME_API_KEY", raising=False)


@pytest.fixture
def photo(photos):
    make_image(photos / "a.png")
    return photos


@pytest.fixture
def tabby(server):
    server.kind = "tabbyapi"
    server.offers = list(EXL3)
    server.model_path = "/models/Other-9B-exl3/4.0bpw"
    return server


def names_sent(server):
    return {body.get("model") for _, body in server.requests}


def nothing_was_done(photos, work, before):
    return snapshot(photos) == before and not (work / "proposals.csv").exists()


# ── A llama.cpp with several models ──────────────────────────────────────────


@pytest.mark.parametrize(
    "asked", ["Other-9B-Q8_0", "other-9b-q8_0.gguf", "D:\\models\\Other-9B-Q8_0.gguf"]
)
def test_a_name_can_be_written_in_several_ways(run, photo, server, asked):
    server.offers = GGUF
    assert run("--input", photo, "--model", asked) == 0
    assert names_sent(server) == {"Other-9B-Q8_0"}


def test_a_model_that_llama_cpp_does_not_have_stops_the_run(run, photo, work, server, caplog):
    server.offers = GGUF
    before = snapshot(photo)
    assert run("--input", photo, "--model", "Missing-7B", "--apply") == 2
    assert f"doesn't have Missing-7B. It has: {', '.join(GGUF)}" in caplog.text
    assert not server.requests
    assert nothing_was_done(photo, work, before)


def test_part_of_a_name_is_not_guessed_at(run, photo, server, caplog):
    server.offers = GGUF
    assert run("--input", photo, "--model", "Qwen3.5") == 2
    assert "doesn't have Qwen3.5" in caplog.text


def test_a_model_that_cannot_see_is_refused_before_it_is_loaded(run, photo, server, caplog):
    server.offers, server.blind = GGUF, ["Other-9B-Q8_0"]
    server.model_path = "/models/nothing"
    assert run("--input", photo, "--model", "Other-9B-Q8_0") == 2
    assert "can't see photos" in caplog.text
    assert server.model_path == "/models/nothing"


def test_only_models_that_can_see_are_suggested(run, photo, server, caplog):
    server.offers, server.blind = GGUF, ["Other-9B-Q8_0"]
    assert run("--input", photo, "--model", "Missing-7B") == 2
    assert "It has: Qwen3.5-4B-Q4_K_M, Qwen3.5-9B-Q8_0. " in caplog.text


def test_a_copy_of_the_default_that_can_see_is_preferred(run, photo, server):
    server.offers = ["Qwen3.5-9B-Q8_0", "Qwen3.5-9B-UD-Q8_K_XL"]
    server.blind = ["Qwen3.5-9B-Q8_0"]
    server.model_path = "/models/Qwen3.5-9B-Q8_0/Qwen3.5-9B-Q8_0.gguf"
    assert run("--input", photo) == 0
    assert names_sent(server) == {"Qwen3.5-9B-UD-Q8_K_XL"}


# ── A llama.cpp with one model ───────────────────────────────────────────────


@pytest.mark.parametrize("asked", ["Stand-In-9B-Q8_0", "/models/stand-in-9b-q8_0.gguf"])
def test_the_model_that_is_loaded_can_be_named(run, photo, server, caplog, asked):
    assert run("--input", photo, "--model", asked) == 0
    assert "No model was named" not in caplog.text
    assert names_sent(server) == {None}


def test_a_llama_cpp_with_one_model_never_stands_in_for_another(run, photo, work, server, caplog):
    before = snapshot(photo)
    assert run("--input", photo, "--model", "Other-9B-Q8_0", "--apply") == 2
    assert "has Stand-In-9B-Q8_0.gguf, and not Other-9B-Q8_0" in caplog.text
    assert "--models-dir" in caplog.text
    assert not server.requests
    assert nothing_was_done(photo, work, before)


def test_a_model_in_another_place_is_another_model(run, photo, server):
    """Its file name is the same, but its folder shows that it isn't the one that was named."""
    assert run("--input", photo, "--model", "/elsewhere/Stand-In-9B-Q8_0.gguf") == 2


def test_the_default_can_be_asked_for_by_its_own_name(run, photo, server, caplog):
    server.offers = GGUF
    assert run("--input", photo, "--model", DEFAULT_MODEL) == 0
    assert names_sent(server) == {"Qwen3.5-9B-Q8_0"}
    server.offers = []
    server.model_path = "/models/Other-9B-Q8_0.gguf"
    assert run("--input", photo, "--model", DEFAULT_MODEL) == 2


# ── TabbyAPI ─────────────────────────────────────────────────────────────────


def test_tabbyapi_loads_the_default_when_it_has_no_model_loaded(run, photo, tabby, caplog):
    tabby.model_path = None
    assert run("--input", photo) == 0
    assert tabby.loads == ["Qwen3.5-9B-exl3/8.0bpw"]
    assert "No model was named" not in caplog.text


def test_tabbyapi_loads_a_named_model_when_it_has_none(run, photo, tabby):
    tabby.model_path = None
    assert run("--input", photo, "--model", "Plain-3B") == 0
    assert tabby.loads == ["Plain-3B"]


def test_a_loaded_model_is_never_unloaded_without_a_yes(run, photo, work, tabby, caplog):
    before = snapshot(photo)
    assert run("--input", photo, "--model", "Plain-3B", "--apply") == 3
    assert "has Other-9B-exl3/4.0bpw loaded, which another program may be using" in caplog.text
    assert "add --replace-model" in caplog.text
    assert not tabby.loads and not tabby.requests
    assert nothing_was_done(photo, work, before)

    assert run("--input", photo, "--model", "Plain-3B", "--replace-model") == 0
    assert tabby.loads == ["Plain-3B"]
    assert "in place of Other-9B-exl3/4.0bpw" in caplog.text


def test_the_loaded_model_is_used_and_stays_when_no_other_is_named(run, photo, tabby, caplog):
    assert run("--input", photo, "--replace-model") == 0
    assert "this run uses the one the server has loaded: Other-9B-exl3/4.0bpw" in caplog.text
    assert run("--input", photo, "--model", "Other-9B-exl3/4.0bpw", "--replace-model") == 0
    assert not tabby.loads


def test_a_name_that_two_models_share_is_not_guessed_at(run, photo, tabby, caplog):
    assert run("--input", photo, "--model", "4.0bpw", "--replace-model") == 2
    assert "can mean several models" in caplog.text
    assert "Qwen3.5-9B-exl3/4.0bpw, Other-9B-exl3/4.0bpw" in caplog.text
    assert not tabby.loads


def test_models_in_folders_with_one_name_never_share_captions(run, photo, tabby):
    for name in EXL3[1:3]:
        assert run("--input", photo, "--model", name, "--replace-model") == 0
    assert len(transformers.calls) == 2


@pytest.mark.parametrize("served", [None, "house-model"])
def test_a_normal_key_cannot_change_the_model(run, photo, tabby, caplog, monkeypatch, served):
    tabby.key, tabby.admin_key, tabby.served_name = "normal", "admin", served
    monkeypatch.setenv("DUBFRAME_API_KEY", "normal")
    assert run("--input", photo, "--model", "Plain-3B", "--replace-model") == 2
    assert "and not Plain-3B. TabbyAPI only shows and loads its other models" in caplog.text
    # The loaded one can still be named, and one in a folder of the same name isn't taken for it.
    assert run("--input", photo, "--model", "Other-9B-exl3/4.0bpw") == 0
    assert run("--input", photo, "--model", "Qwen3.5-9B-exl3/4.0bpw") == 2
    monkeypatch.setenv("DUBFRAME_API_KEY", "admin")
    assert run("--input", photo, "--model", "Plain-3B", "--replace-model") == 0


def test_a_normal_key_with_nothing_loaded_is_explained(run, photo, tabby, caplog, monkeypatch):
    tabby.key, tabby.admin_key, tabby.model_path = "normal", "admin", None
    monkeypatch.setenv("DUBFRAME_API_KEY", "normal")
    assert run("--input", photo) == 2
    assert "has no model loaded. TabbyAPI only shows" in caplog.text


def test_models_with_one_served_name_never_share_captions(run, photo, tabby, monkeypatch):
    tabby.key, tabby.admin_key, tabby.served_name = "normal", "admin", "house-model"
    monkeypatch.setenv("DUBFRAME_API_KEY", "normal")
    assert run("--input", photo) == 0
    tabby.model_path = "/models/Qwen3.5-9B-exl3/4.0bpw"
    assert run("--input", photo) == 0
    assert len(transformers.calls) == 2


def test_a_model_that_fails_to_load_is_explained(run, photo, work, tabby, caplog):
    tabby.load_problem = "Insufficient VRAM"
    before = snapshot(photo)
    assert run("--input", photo, "--model", "Plain-3B", "--replace-model", "--apply") == 2
    assert "couldn't load Plain-3B (Insufficient VRAM)" in caplog.text
    assert "It unloaded Other-9B-exl3/4.0bpw for this" in caplog.text
    assert not tabby.requests
    assert nothing_was_done(photo, work, before)


def test_a_loading_report_that_breaks_off_counts_as_a_failure(
    run, photo, tabby, caplog, monkeypatch
):
    real = tabby.loading_report
    monkeypatch.setattr(tabby, "loading_report", lambda name: real(name).partition("\r\n")[0])
    assert run("--input", photo, "--model", "Plain-3B", "--replace-model") == 2
    assert "it never said that it was done" in caplog.text


def test_a_loaded_model_that_cannot_see_is_refused(run, photo, tabby, caplog):
    tabby.blind = ["Plain-3B"]
    assert run("--input", photo, "--model", "Plain-3B", "--replace-model") == 2
    assert "Plain-3B" in caplog.text and "can't see photos" in caplog.text
    assert not tabby.requests


def test_ctrl_c_while_tabbyapi_loads_a_model(run, photo, tabby, capsys):
    tabby.load_seconds = 20
    threading.Timer(0.5, shutdown.handle_signal, (signal.SIGINT, None)).start()
    started = time.monotonic()
    assert run("--input", photo, "--model", "Plain-3B", "--replace-model") == 130
    assert time.monotonic() - started < 5
    assert "Stopped. No photo was changed." in capsys.readouterr().out


def test_another_program_that_changes_the_model_right_after_is_noticed(
    run, photo, tabby, caplog, monkeypatch
):
    real = tabby.loading_report

    def report(name):
        text = real(name)
        tabby.model_path = "/models/Qwen3.5-9B-exl3/4.0bpw"
        return text

    monkeypatch.setattr(tabby, "loading_report", report)
    assert run("--input", photo, "--model", "Plain-3B", "--replace-model") == 2
    assert "but it has Qwen3.5-9B-exl3/4.0bpw loaded" in caplog.text


def test_a_model_that_changes_during_the_first_check_is_noticed(
    run, photo, tabby, caplog, monkeypatch
):
    tabby.model_path = "/models/Qwen3.5-9B-exl3/4.0bpw"
    real = tabby.answers_as

    def answers_as(body):
        tabby.model_path = "/models/Other-9B-exl3/4.0bpw"
        return real(body)

    monkeypatch.setattr(tabby, "answers_as", answers_as)
    assert run("--input", photo) == 2
    assert "changed its model during this run" in caplog.text
    assert not transformers.calls


def test_the_size_marks_the_loaded_model_when_its_path_says_nothing():
    """Its folder can be a link to another place."""
    offers = (Offer("one"), Offer("two", size=5))
    marked = mark_loaded(offers, "/elsewhere/real-folder", {})
    assert [(offer.name, offer.loaded) for offer in marked] == [("one", False), ("two", True)]


# ── Other servers ────────────────────────────────────────────────────────────


@pytest.fixture
def other(server):
    server.kind = "other"
    server.offers = ["first:9b", "second:3b"]
    return server


def test_another_server_is_told_the_name(run, photo, other):
    assert run("--input", photo, "--model", "second:3b") == 0
    assert names_sent(other) == {"second:3b"}


def test_another_server_with_several_models_needs_a_name(run, photo, other, caplog):
    assert run("--input", photo) == 2
    assert "Name one with --model. It has: first:9b, second:3b" in caplog.text


def test_the_only_model_of_another_server_is_used(run, photo, other, caplog):
    other.offers = ["first:9b"]
    assert run("--input", photo) == 0
    assert "this run uses the one the server has loaded: first:9b" in caplog.text


@pytest.mark.parametrize(
    ("answers", "said"), [("first:9b", "came from first:9b"), (None, "it did not name")]
)
def test_an_answer_from_another_model_stops_the_run(
    run, photo, other, caplog, monkeypatch, answers, said
):
    monkeypatch.setattr(other, "answers_as", lambda _body: answers)
    assert run("--input", photo, "--model", "second:3b") == 2
    assert "was asked for second:3b" in caplog.text and said in caplog.text
    assert not transformers.calls


def test_a_server_without_a_list_must_answer_with_the_named_model(
    run, photo, other, caplog, monkeypatch
):
    monkeypatch.setattr(other, "cards", lambda _admin: [])
    other.offers = []
    other.model_path = "wanted"
    assert run("--input", photo, "--model", "wanted") == 0
    assert run("--input", photo, "--model", "missing") == 2
    assert "came from wanted" in caplog.text
    caplog.clear()
    assert run("--input", photo) == 0
    assert "the one the server has loaded: wanted" in caplog.text


# ── A model that changes during a run ────────────────────────────────────────


@pytest.mark.parametrize(
    ("kind", "before", "after"),
    [
        ("llama.cpp", "/models/One.gguf", "/models/Two.gguf"),
        ("llama.cpp", "/one/Model.gguf", "/two/Model.gguf"),
        ("tabbyapi", "/models/One", "/models/Two"),
        # Its replies say 4.0bpw for both of these.
        ("tabbyapi", "/models/Qwen3.5-9B-exl3/4.0bpw", "/models/Other-9B-exl3/4.0bpw"),
    ],
)
def test_no_caption_is_kept_from_a_model_that_came_in_between(
    run, photos, work, server, caplog, kind, before, after
):
    server.kind, server.model_path = kind, before
    for index in range(12):
        make_image(photos / f"{index:02}.png", size=(64 + index, 48))

    def swap(count):
        if count == 5:
            server.model_path = after

    transformers.on_generate = swap
    files = snapshot(photos)
    assert run("--input", photos, "--apply", "--parallel", "1") == 2
    assert "changed its model during this run" in caplog.text
    assert nothing_was_done(photos, work, files)

    # With the first model back, the four captions it had made are still there.
    transformers.reset()
    server.model_path = before
    assert run("--input", photos) == 0
    assert len(transformers.calls) == 8
    assert len(read_rows(work / "proposals.csv")) == 12


def test_a_reply_that_names_another_model_is_enough_to_stop(run, photos, server, caplog):
    """A server that says nothing about itself still names the model in its replies."""
    server.has_props = False
    for index in range(4):
        make_image(photos / f"{index}.png", size=(64 + index, 48))

    def swap(_count):
        server.model_path = "/models/Two.gguf"

    transformers.on_generate = swap
    assert run("--input", photos, "--parallel", "1") == 2
    assert "changed its model during this run" in caplog.text and "to Two.gguf" in caplog.text
    assert len(transformers.calls) == 2


def test_a_server_that_says_nothing_for_a_moment_does_not_stop_the_run(
    run, photos, server, monkeypatch
):
    for index in range(4):
        make_image(photos / f"{index}.png", size=(64 + index, 48))

    def silent(_count):
        server.has_props = False

    transformers.on_generate = silent
    assert run("--input", photos, "--parallel", "1") == 0


# ── Showing the models ───────────────────────────────────────────────────────


def test_the_models_of_llama_cpp_are_listed(run, server, capsys):
    server.offers, server.blind = GGUF, ["Other-9B-Q8_0"]
    server.model_path = "/models/Qwen3.5-4B-Q4_K_M/x.gguf"
    assert run("--list-models") == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[1:] == [
        "  Qwen3.5-4B-Q4_K_M  (loaded)",
        "  Qwen3.5-9B-Q8_0  (Dubframe's default)",
        "  Other-9B-Q8_0  (can't see photos)",
    ]
    assert not server.requests


def test_the_models_of_tabbyapi_are_listed(run, tabby, capsys, monkeypatch):
    assert run("--list-models") == 0
    shown = capsys.readouterr().out
    assert "  Qwen3.5-9B-exl3/8.0bpw  (Dubframe's default)" in shown
    assert "  Other-9B-exl3/4.0bpw  (loaded)" in shown
    assert "  Qwen3.5-9B-exl3/4.0bpw\n" in shown
    assert "admin key" not in shown

    tabby.key, tabby.admin_key = "normal", "admin"
    monkeypatch.setenv("DUBFRAME_API_KEY", "normal")
    assert run("--list-models") == 0
    shown = capsys.readouterr().out
    assert "Other-9B-exl3/4.0bpw  (loaded)" in shown and "Plain-3B" not in shown
    assert "admin key" in shown
    assert not tabby.loads


def test_the_one_model_of_a_llama_cpp_is_listed(run, server, capsys):
    assert run("--list-models") == 0
    shown = capsys.readouterr().out
    assert "  Stand-In-9B-Q8_0.gguf  (loaded)" in shown and "--models-dir" in shown


def test_a_tabbyapi_without_models(run, tabby, capsys):
    tabby.offers, tabby.model_path = [], None
    assert run("--list-models") == 0
    assert "  none" in capsys.readouterr().out


@pytest.mark.parametrize(
    "args",
    [
        ["--list-models", "--engine", "transformers"],
        ["--replace-model", "--engine", "transformers"],
        ["--list-models", "--apply"],
        ["--list-models", "--copy", "--output-dir", "x"],
    ],
)
def test_options_that_do_not_go_together(run, args, capsys):
    with pytest.raises(SystemExit) as raised:
        run(*args)
    assert raised.value.code == 2


# ── Names ────────────────────────────────────────────────────────────────────


def test_an_exact_name_wins_over_a_looser_reading():
    offers = (Offer("deep/Model"), Offer("Model"), Offer("MODEL"))
    assert [offer.name for offer in matching("Model", offers)] == ["Model"]
    assert [offer.name for offer in matching("model", offers)] == ["Model", "MODEL"]
    assert matching("odel", offers) == []


@pytest.mark.parametrize(
    ("path", "loaded"),
    [
        ("D:\\models\\Other-9B-exl3\\4.0bpw", "Other-9B-exl3/4.0bpw"),
        ("/models/Plain-3B/", "Plain-3B"),
        ("/elsewhere/Big-Plain-3B", "Big-Plain-3B"),
    ],
)
def test_the_loaded_model_is_found_by_its_whole_path(path, loaded):
    offers = mark_loaded(tuple(Offer(name) for name in EXL3), path, {})
    assert [offer.name for offer in offers if offer.loaded] == [loaded]


def test_a_list_with_odd_entries_is_still_read(server, monkeypatch):
    cards = [{"id": "good", "meta": None, "status": "x", "architecture": []}, {"id": 5}, {}]
    monkeypatch.setattr(server, "cards", lambda _admin: cards)
    server.kind = "other"
    listing = ModelServer(server.url).look()
    assert [offer.name for offer in listing.offers] == ["good"]


def test_the_key_is_only_sent_to_the_server_and_can_be_given(tabby):
    tabby.key, tabby.admin_key = "normal", "admin"
    assert ModelServer(tabby.url, key="admin").look().may_load
    assert not ModelServer(tabby.url, key="normal").look().may_load
