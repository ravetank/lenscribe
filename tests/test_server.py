"""Captions from a model server: the same for TabbyAPI and llama.cpp, and only on this computer."""

import http.client
import json
import os
import shlex
import signal
import socket
import subprocess
import sys
import threading
import time
from concurrent.futures import Future
from pathlib import Path

import pytest
import torch
import transformers
from helpers import make_image, read_rows, snapshot
from stand_in_server import StandInServer

from dubframe import shutdown
from dubframe.captions import Captions
from dubframe.engine import EngineError, is_default_model
from dubframe.folders import data_folder
from dubframe.pipeline import Captioner, PreparedPhoto
from dubframe.server_engine import Address, error_text

SERVER_SCRIPT = Path(__file__).with_name("stand_in_server.py")


@pytest.fixture(autouse=True)
def _no_waiting(monkeypatch):
    monkeypatch.setattr("dubframe.server_engine.RETRY_AFTER", (0.01, 0.02, 0.05))
    monkeypatch.delenv("DUBFRAME_API_KEY", raising=False)


@pytest.fixture
def free_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def many_photos(folder, count):
    for index in range(count):
        make_image(folder / f"{index:03}.png", size=(64 + index, 48))


def captions_asked(server):
    return [body for _, body in server.requests if "enum" not in json.dumps(body)]


# ── Both servers ─────────────────────────────────────────────────────────────


@pytest.mark.parametrize("kind", ["llama.cpp", "tabbyapi"])
def test_only_the_address_differs_between_servers(run, photos, work, server, kind):
    server.kind = kind
    make_image(photos / "a.png", "red")
    make_image(photos / "b.jpg", "green")

    assert run("--input", photos, "--apply") == 0

    assert sorted(snapshot(photos)) == [
        "plain-green-square__64x48.jpg",
        "plain-red-square__64x48.png",
    ]


def test_the_request_is_what_both_servers_understand(run, photos, server):
    make_image(photos / "a.png")
    run("--input", photos, "--prompt", "Name it.", "--max-new-tokens", "77")

    ((headers, _), (_, body)) = server.requests
    assert "Authorization" not in headers
    assert body["response_format"]["type"] == "json_schema"
    wrapper = body["response_format"]["json_schema"]
    assert set(wrapper) == {"name", "strict", "schema"}
    assert wrapper["schema"]["required"] == ["name"]
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert (body["temperature"], body["max_tokens"], body["stream"]) == (0, 77, False)
    assert "model" not in body, "TabbyAPI would try to load it"
    assert body["messages"][0]["content"][1]["text"].startswith("Name it. ")


def test_large_photos_are_shrunk_for_the_model_only(run, photos, work, server):
    make_image(photos / "a.png", size=(400, 200))
    before = snapshot(photos)
    run("--input", photos, "--max-pixels", "20000")
    assert server.sizes[-1] == (200, 100)
    assert snapshot(photos) == before
    assert read_rows(work / "proposals.csv")[0]["proposed_name"].endswith("__400x200.png")


def test_a_very_thin_photo_still_works(run, photos, work, server):
    make_image(photos / "a.png", size=(9000, 1))
    assert run("--input", photos, "--max-pixels", "100") == 0
    assert read_rows(work / "proposals.csv")[0]["status"] == "ready"


@pytest.mark.parametrize("mode", ["RGBA", "LA", "P", "L", "CMYK", "I;16"])
def test_every_kind_of_pixels_can_be_sent(run, photos, work, mode):
    from PIL import Image

    suffix = ".tif" if mode in ("CMYK", "I;16") else ".png"
    Image.new(mode, (64, 48)).save(photos / f"a{suffix}")
    assert run("--input", photos) == 0
    assert read_rows(work / "proposals.csv")[0]["status"] == "ready"


# ── Several at once ──────────────────────────────────────────────────────────


def test_several_photos_are_captioned_at_once_and_stay_in_order(run, photos, work, server):
    server.seconds = 0.05
    many_photos(photos, 16)
    run("--input", photos)
    assert server.most_busy == 4
    rows = read_rows(work / "proposals.csv")
    assert [Path(row["source_path"]).name for row in rows] == sorted(snapshot(photos))
    assert [int(row["width"]) for row in rows] == list(range(64, 80))


@pytest.mark.parametrize(("slots", "option", "most"), [(1, [], 1), (9, [], 4), (2, [3], 3)])
def test_the_server_or_the_user_decides_how_many(run, photos, server, slots, option, most):
    server.slots, server.seconds = slots, 0.05
    many_photos(photos, 12)
    run("--input", photos, *(["--parallel", *option] if option else []))
    assert server.most_busy == most


def test_identical_photos_in_flight_are_asked_for_once(run, photos, server):
    server.seconds = 0.05
    for index in range(8):
        make_image(photos / f"{index}.png")
    run("--input", photos)
    assert len(captions_asked(server)) == 1


# ── Which model made a caption ───────────────────────────────────────────────


@pytest.mark.parametrize(
    "change", [{"model_path": "/models/other.gguf"}, {"model_size": 5}], ids=["name", "size"]
)
def test_another_model_on_the_server_means_new_captions(run, photos, server, change):
    make_image(photos / "a.png")
    run("--input", photos)
    for name, value in change.items():
        setattr(server, name, value)
    run("--input", photos)
    assert len(transformers.calls) == 2


def test_a_moved_model_file_keeps_its_captions(run, photos, server):
    make_image(photos / "a.png")
    run("--input", photos)
    server.model_path = "D:\\elsewhere\\" + Path(server.model_path).name
    run("--input", photos)
    assert len(transformers.calls) == 1


def test_a_server_that_says_little_about_itself_still_works(run, photos, server):
    server.has_props = False
    make_image(photos / "a.png")
    assert run("--input", photos) == 0
    server.model_path = "/models/other.gguf"
    run("--input", photos)
    assert len(transformers.calls) == 2, "its replies name the model"


def test_a_model_the_server_does_not_use_is_pointed_out(run, photos, server, caplog, monkeypatch):
    make_image(photos / "a.png")
    real = server.chat
    monkeypatch.setattr(server, "chat", lambda body: real({**body, "model": ""}))
    assert run("--input", photos, "--model", "wanted.gguf") == 0
    assert "You asked for wanted.gguf, but the server is using Stand-In" in caplog.text


# ── The JSON rule ────────────────────────────────────────────────────────────


def test_a_server_that_ignores_the_rule_stops_the_run_before_any_photo(
    run, photos, work, server, caplog
):
    server.follows_rule = False
    make_image(photos / "a.png")
    assert run("--input", photos, "--apply") == 2
    assert "ignores the rule to answer in JSON" in caplog.text
    assert not captions_asked(server)
    assert list(snapshot(photos)) == ["a.png"]
    assert not (work / "proposals.csv").exists()


@pytest.mark.parametrize(
    ("answer", "said"),
    [
        ("a red tractor", "wasn't the JSON asked for"),
        ('{"title": "x"}', "wasn't the JSON asked for"),
        ('["name"]', "wasn't the JSON asked for"),
        ('{"name": 5}', "an empty name"),
        ('{"name": "  "}', "an empty name"),
        (('{"name": "a red tr', "length"), "cut off after 128 tokens"),
        (500, "error 500: it went wrong"),
        (None, None),
    ],
)
@pytest.mark.parametrize("kind", ["llama.cpp", "tabbyapi"])
def test_one_bad_answer_is_one_error_row(run, photos, work, server, kind, answer, said, caplog):
    server.kind = kind
    many_photos(photos, 6)
    server.answer = lambda _body: answer if server.sizes_seen() == 3 else None
    counter = iter(range(1, 100))
    server.sizes_seen = lambda: next(counter)

    assert run("--input", photos, "--parallel", "1") == 0

    statuses = [row["status"] for row in read_rows(work / "proposals.csv")]
    if said is None:
        assert statuses == ["ready"] * 6
        return
    assert statuses == ["ready", "ready", "error", "ready", "ready", "ready"]
    assert said in caplog.text

    server.answer = None
    run("--input", photos)
    assert {row["status"] for row in read_rows(work / "proposals.csv")} == {"ready"}


def test_thinking_before_the_answer_is_dropped(run, photos, work, server):
    make_image(photos / "a.png")
    server.answer = lambda _body: '<think>{"name": "no"}</think>\n{"name": "two happy dogs"}'
    run("--input", photos)
    assert read_rows(work / "proposals.csv")[0]["caption"] == "two happy dogs"


def test_five_failures_in_a_row_stop_the_run(run, photos, work, server, caplog):
    many_photos(photos, 30)
    server.answer = lambda _body: 500
    assert run("--input", photos, "--parallel", "1", "--apply") == 2
    assert "failed on 5 photos in a row" in caplog.text
    assert len(captions_asked(server)) == 5
    assert not (work / "proposals.csv").exists()


def test_no_photo_is_tried_once_the_engine_has_failed(photos, tmp_path):
    asked = []

    class Failing:
        at_once = 1
        settings = {}

        def caption(self, prepared):
            asked.append(prepared)
            raise EngineError("gone")

    def prepared(number):
        future = Future()
        future.set_result(PreparedPhoto(str(number), 1, 1, 1, number))
        return future

    with Captions(tmp_path / "c.db", {}) as captions:
        captioner = Captioner(Failing(), captions, 1)
        with pytest.raises(EngineError):
            captioner._caption(photos / "1.png", prepared(1))
        assert captioner._caption(photos / "2.png", prepared(2)) is None
    assert asked == [1]


def test_failures_that_are_not_in_a_row_do_not(run, photos, work, server):
    many_photos(photos, 24)
    counter = iter(range(100))
    server.answer = lambda _body: 500 if next(counter) % 4 else None
    assert run("--input", photos, "--parallel", "1") == 0
    statuses = [row["status"] for row in read_rows(work / "proposals.csv")]
    assert statuses.count("error") == 18


def test_unreadable_photos_do_not_count_as_server_failures(run, photos, work):
    for index in range(8):
        (photos / f"{index}.png").write_bytes(b"not a picture %d" % index)
    make_image(photos / "z.png")
    assert run("--input", photos) == 0
    statuses = [row["status"] for row in read_rows(work / "proposals.csv")]
    assert statuses == ["error"] * 8 + ["ready"]


# ── Photos stay on this computer ─────────────────────────────────────────────


@pytest.mark.parametrize(
    "address",
    [
        "http://192.168.1.20:5000",
        "https://example.com/v1",
        "example.com:5000",
        "http://localhost.example.com",
        "http://127.0.0.1.example.com",
        "http://2130706433:80",
        "http://0.0.0.0:8080",
        "http://[2001:db8::1]:8080",
    ],
)
def test_an_address_elsewhere_is_refused(run, photos, address, monkeypatch, caplog):
    def no_connection(*_args, **_kwargs):
        pytest.fail("a connection was made")

    monkeypatch.setattr(http.client.HTTPConnection, "connect", no_connection)
    make_image(photos / "a.png")
    assert run("--input", photos, "--server", address) == 2
    assert "your photos would leave it" in caplog.text
    assert Address(address, allow_remote=True).host


@pytest.mark.parametrize(
    ("address", "shown"),
    [
        ("http://127.0.0.1:5000/v1/", "http://127.0.0.1:5000"),
        ("localhost:5000", "http://localhost:5000"),
        ("http://127.8.8.8", "http://127.8.8.8"),
        ("http://[::1]:8080/v1", "http://[::1]:8080"),
        ("http://127.0.0.1:9/llm/v1", "http://127.0.0.1:9/llm"),
    ],
)
def test_addresses_on_this_computer(address, shown):
    assert Address(address, allow_remote=False).shown == shown


@pytest.mark.parametrize(
    "address",
    ["ftp://127.0.0.1", "http://", "http://me:secret@127.0.0.1", "http://127.0.0.1:99999"],
)
def test_a_bad_address_is_explained(address):
    with pytest.raises(EngineError) as raised:
        Address(address, allow_remote=False)
    assert "secret" not in str(raised.value)


def test_localhost_works_without_looking_the_name_up(run, photos, server, monkeypatch):
    real = socket.getaddrinfo

    def only_numbers(host, *args, **kwargs):
        assert host != "localhost"
        return real(host, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", only_numbers)
    make_image(photos / "a.png")
    assert run("--input", photos, "--server", f"http://localhost:{server.port}/v1") == 0


def test_a_proxy_never_sees_the_photos(run, photos, monkeypatch):
    for name in ("http_proxy", "HTTP_PROXY", "all_proxy", "https_proxy"):
        monkeypatch.setenv(name, "http://127.0.0.1:1")
    make_image(photos / "a.png")
    assert run("--input", photos) == 0


# ── Keys ─────────────────────────────────────────────────────────────────────


def test_a_key_comes_from_the_environment_and_is_never_shown(
    run, photos, work, server, monkeypatch, caplog, capsys
):
    caplog.set_level("DEBUG")
    server.kind, server.key = "tabbyapi", "a-secret-key"
    make_image(photos / "a.png")

    assert run("--input", photos, "--apply") == 2
    assert "wants a key" in caplog.text and "DUBFRAME_API_KEY" in caplog.text

    monkeypatch.setenv("DUBFRAME_API_KEY", "wrong-key")
    assert run("--input", photos, "--apply") == 2
    assert "didn't accept the key" in caplog.text

    monkeypatch.setenv("DUBFRAME_API_KEY", "a-secret-key")
    assert run("--input", photos, "--apply", "-vv") == 0

    shown = capsys.readouterr()
    written = b"".join(path.read_bytes() for path in work.rglob("*") if path.is_file())
    kept = b"".join(path.read_bytes() for path in data_folder().rglob("*") if path.is_file())
    for key in ("a-secret-key", "wrong-key"):
        assert key not in caplog.text + shown.out + shown.err
        assert key.encode() not in written + kept


# ── A server that isn't ready, or goes away ──────────────────────────────────


def test_no_server_is_explained(run, photos, free_port, caplog):
    make_image(photos / "a.png")
    assert run("--input", photos, "--server", f"127.0.0.1:{free_port}") == 2
    assert f"No model server answers at http://127.0.0.1:{free_port}" in caplog.text


def test_a_folder_without_photos_needs_no_server(run, photos, free_port, capsys):
    assert run("--input", photos, "--server", f"127.0.0.1:{free_port}") == 0
    assert "No images to process" in capsys.readouterr().out


def test_a_model_that_is_still_loading_is_waited_for(run, photos, server):
    server.loading = 2
    make_image(photos / "a.png")
    assert run("--input", photos) == 0


def test_a_model_without_vision_is_refused(run, photos, server, caplog):
    server.vision = False
    make_image(photos / "a.png")
    assert run("--input", photos) == 2
    assert "loaded without vision" in caplog.text
    assert not server.requests

    server.has_props = False
    assert run("--input", photos) == 2
    assert "image input is not supported" in caplog.text


def test_a_model_that_gets_the_test_colour_wrong_is_pointed_out(run, photos, caplog, monkeypatch):
    monkeypatch.setattr(transformers, "_colour_name", lambda _image: "red")
    make_image(photos / "a.png")
    assert run("--input", photos) == 0
    assert "called a plain green test picture red" in caplog.text


def test_finished_captions_survive_a_server_that_dies(run, photos, work, server, caplog, capsys):
    """MOD-5: stop the server partway through. A second run does only the rest."""
    own = StandInServer()
    many_photos(photos, 20)

    def die_after(count):
        if count == 7:
            own.dead = True
            threading.Thread(target=own.close).start()

    transformers.on_generate = die_after
    before = snapshot(photos)
    address = f"http://127.0.0.1:{own.port}"
    assert run("--input", photos, "--apply", "--server", address, "--parallel", "1") == 2
    assert "stopped answering" in caplog.text and "finished captions are kept" in caplog.text
    assert snapshot(photos) == before
    assert not (work / "proposals.csv").exists()

    transformers.reset()
    assert run("--input", photos) == 0
    assert len(transformers.calls) == 13
    assert len(read_rows(work / "proposals.csv")) == 20


def test_a_connection_that_breaks_once_is_tried_again(run, photos, server, monkeypatch):
    many_photos(photos, 5)
    real = http.client.HTTPConnection.getresponse
    broken = iter([True, True])

    def getresponse(self):
        if server.requests and len(captions_asked(server)) == 3 and next(broken, False):
            raise ConnectionResetError("reset")
        return real(self)

    monkeypatch.setattr(http.client.HTTPConnection, "getresponse", getresponse)
    assert run("--input", photos, "--parallel", "1") == 0


# ── Stopping ─────────────────────────────────────────────────────────────────


def test_ctrl_c_does_not_wait_for_slow_captions(run, photos, server):
    server.seconds = 30
    many_photos(photos, 8)
    threading.Timer(0.7, shutdown.handle_signal, (signal.SIGINT, None)).start()
    started = time.monotonic()
    assert run("--input", photos) == 130
    assert time.monotonic() - started < 5


def test_ctrl_c_while_the_model_loads(run, photos, server, capsys):
    server.loading = 10_000
    make_image(photos / "a.png")
    threading.Timer(0.5, shutdown.handle_signal, (signal.SIGINT, None)).start()
    assert run("--input", photos) == 130
    assert "Stopped. No photo was changed." in capsys.readouterr().out


# ── Starting a server ────────────────────────────────────────────────────────


def start_command(port, *options):
    command = [sys.executable, str(SERVER_SCRIPT), str(port), *options]
    return subprocess.list2cmdline(command) if os.name == "nt" else shlex.join(command)


@pytest.fixture
def stubs_for_the_child(monkeypatch):
    monkeypatch.setenv("PYTHONPATH", str(SERVER_SCRIPT.with_name("stubs")))


def answers(port):
    try:
        socket.create_connection(("127.0.0.1", port), timeout=5).close()
    except OSError:
        return False
    return True


@pytest.mark.usefixtures("stubs_for_the_child")
def test_a_server_can_be_started_for_the_run_and_is_stopped_after(run, photos, free_port):
    make_image(photos / "a.png")
    address = f"127.0.0.1:{free_port}"
    command = start_command(free_port)
    assert run("--input", photos, "--apply", "--server", address, "--start-server", command) == 0
    assert list(snapshot(photos)) == ["plain-red-square__64x48.png"]
    assert not answers(free_port)
    assert "ready" in (data_folder() / "server.log").read_text(encoding="utf-8")


def test_a_server_that_already_runs_is_used_and_left_running(run, photos, work, server):
    make_image(photos / "a.png")
    command = "no-such-program --api-key a-secret-key"
    assert run("--input", photos, "--apply", "--start-server", command) == 0
    assert answers(server.port)
    record = (work / "rename_log.json").read_text(encoding="utf-8")
    assert "allow_remote_server" in record and "a-secret-key" not in record


@pytest.mark.usefixtures("stubs_for_the_child")
def test_a_server_that_fails_to_start_is_explained(run, photos, free_port, caplog):
    make_image(photos / "a.png")
    address = f"127.0.0.1:{free_port}"
    command = start_command(free_port, "--fail")
    assert run("--input", photos, "--server", address, "--start-server", command) == 2
    assert "ended with code 3" in caplog.text and "out of memory" in caplog.text

    assert run("--input", photos, "--server", address, "--start-server", "no-such-program") == 2
    assert "couldn't be started" in caplog.text


@pytest.mark.usefixtures("stubs_for_the_child")
def test_ctrl_c_also_stops_the_server_it_started(run, photos, free_port):
    many_photos(photos, 3)
    transformers.on_generate = None
    threading.Timer(1.5, shutdown.handle_signal, (signal.SIGINT, None)).start()
    command = start_command(free_port)
    monotonic = time.monotonic()
    code = run("--input", photos, "--server", f"127.0.0.1:{free_port}", "--start-server", command)
    assert code in (0, 130)
    assert time.monotonic() - monotonic < 20
    assert not answers(free_port)


# ── Checking the engine ──────────────────────────────────────────────────────


@pytest.mark.parametrize("kind", ["llama.cpp", "tabbyapi"])
def test_probe_tells_whether_captions_will_work(run, server, capsys, kind):
    server.kind = kind
    assert run("--probe") == 0
    shown = capsys.readouterr().out
    assert server.url in shown and "Stand-In-9B-Q8_0.gguf" in shown
    assert "JSON rule:      followed" in shown
    assert "Photos at once: 4" in shown


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ('{"error": {"message": "bad  image"}}', "bad image"),
        ('{"detail": "no key"}', "no key"),
        ('{"detail": [{"loc": 1}]}', '[{"loc": 1}]'),
        ("<html>oops", "<html>oops"),
        ("", "no reason given"),
    ],
)
def test_error_messages_are_found_in_every_wrapping(text, message):
    assert error_text(text) == message


# ── The default model ────────────────────────────────────────────────────────

SEVERAL = ["Qwen3.5-4B-Q4_K_M", "Qwen3.5-9B-Q4_K_M", "Qwen3.5-9B-Q8_0", "Other-9B-Q8_0"]


@pytest.mark.parametrize(
    "name",
    [
        "Qwen3.5-9B-Q8_0.gguf",
        "Qwen3.5-9B-Q8_0",
        "D:\\models\\Qwen3.5-9B-Q8_0.gguf",
        "/models/9B/Qwen3.5-9B-UD-Q8_K_XL.gguf",
        "unsloth/Qwen3.5-9B-GGUF:Q8_0",
        "Qwen3.5-9B-exl3-8.0bpw",
        "qwen3.5-9b-8bit",
    ],
)
def test_names_of_the_default_model(name):
    assert is_default_model(name)


@pytest.mark.parametrize(
    "name",
    [
        "Qwen3.5-9B-Q4_K_M.gguf",
        "Qwen3.5-9B",
        "Qwen3.5-4B-Q8_0.gguf",
        "Qwen3.8-9B-Q8_0.gguf",
        "Qwen3.5-9B-Some-Finetune-Q8_0.gguf",
        "My-Qwen3.5-9B-Q8_0.gguf",
        "Qwen3x5-9B-Q8_0.gguf",
        "Qwen3.5-9B-exl3-4.8bpw",
        "unknown",
    ],
)
def test_names_of_other_models(name):
    assert not is_default_model(name)


def test_nothing_is_said_when_the_server_has_the_default_model(run, photos, server, caplog, capsys):
    server.model_path = "/models/Qwen3.5-9B-Q8_0.gguf"
    make_image(photos / "a.png")
    assert run("--input", photos) == 0
    assert "No model was named" not in caplog.text
    assert "model" not in server.requests[-1][1], "a server with one model needs no name"
    assert run("--probe") == 0
    assert "Qwen3.5-9B-Q8_0.gguf (Dubframe's default)" in capsys.readouterr().out


@pytest.mark.parametrize("kind", ["llama.cpp", "tabbyapi"])
def test_another_loaded_model_is_used_and_named(run, photos, server, caplog, capsys, kind):
    server.kind = kind
    server.model_path = "/models/Qwen3.5-9B-Q4_K_M.gguf"
    make_image(photos / "a.png")
    assert run("--input", photos) == 0
    assert "this run uses the one the server has loaded: Qwen3.5-9B-Q4_K_M.gguf" in caplog.text
    assert "default is Qwen3.5-9B 8-bit" in caplog.text
    run("--probe")
    assert "(Dubframe's default)" not in capsys.readouterr().out


def test_naming_the_model_needs_no_reminder(run, photos, server, caplog):
    make_image(photos / "a.png")
    assert run("--input", photos, "--model", "Qwen3.5-4B-Q4_K_M.gguf") == 0
    assert "No model was named" not in caplog.text
    assert "You asked for" not in caplog.text


def test_a_server_with_several_models_gets_asked_for_the_default(run, photos, server, caplog):
    server.offers = SEVERAL
    server.model_path = "/models/Other-9B-Q8_0/Other-9B-Q8_0.gguf"
    make_image(photos / "a.png")
    assert run("--input", photos) == 0
    assert {body["model"] for _, body in server.requests} == {"Qwen3.5-9B-Q8_0"}
    assert "No model was named" not in caplog.text
    assert "You asked for" not in caplog.text


def test_a_loaded_copy_of_the_default_is_preferred(run, photos, server):
    server.offers = ["Qwen3.5-9B-Q8_0", "Qwen3.5-9B-UD-Q8_K_XL"]
    server.model_path = "/models/Qwen3.5-9B-UD-Q8_K_XL/Qwen3.5-9B-UD-Q8_K_XL.gguf"
    make_image(photos / "a.png")
    assert run("--input", photos) == 0
    assert {body["model"] for _, body in server.requests} == {"Qwen3.5-9B-UD-Q8_K_XL"}


def test_each_run_can_use_another_model(run, photos, server, caplog):
    server.offers = SEVERAL
    make_image(photos / "a.png")
    for name in (SEVERAL[0], SEVERAL[3], SEVERAL[0]):
        server.requests.clear()
        assert run("--input", photos, "--model", name) == 0
        assert {body["model"] for _, body in server.requests} == {name}
    server.requests.clear()
    assert run("--input", photos) == 0
    assert {body["model"] for _, body in server.requests} == {"Qwen3.5-9B-Q8_0"}
    assert "You asked for" not in caplog.text


def test_several_models_without_the_default_stop_the_run(run, photos, work, server, caplog):
    server.offers = ["Qwen3.5-4B-Q4_K_M", "Other-9B-Q8_0"]
    make_image(photos / "a.png")
    assert run("--input", photos) == 2
    assert "Name one with --model. It has: Qwen3.5-4B-Q4_K_M, Other-9B-Q8_0" in caplog.text
    assert server.requests == [], "nothing was loaded by guessing"
    assert not (work / "proposals.csv").exists()


def test_pytorch_says_that_it_has_its_own_default(run, photos, caplog, monkeypatch):
    monkeypatch.setattr(torch.cuda, "available", True)
    make_image(photos / "a.png")
    assert run("--input", photos, "--engine", "transformers") == 0
    assert "PyTorch uses Qwen/Qwen3-VL-8B-Instruct" in caplog.text
    caplog.clear()
    run("--input", photos, "--engine", "transformers", "--model", "Qwen/Qwen3-VL-4B-Instruct")
    assert "No model was named" not in caplog.text
