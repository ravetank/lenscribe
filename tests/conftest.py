import signal

import pytest
import torch
import transformers
from helpers import make_image, read_rows
from stand_in_server import StandInServer

from dubframe import cli, shutdown


@pytest.fixture(autouse=True)
def _clean_state(monkeypatch, tmp_path_factory):
    """Undo what one run of the renamer leaves behind in the process."""
    if torch.__version__ != "stand-in":
        pytest.exit("The tests must load tests/stubs, not a real PyTorch.", returncode=3)
    transformers.reset()
    # Keep the tests away from the real captions and settings of whoever runs them.
    home = tmp_path_factory.mktemp("home")
    for name in ("APPDATA", "LOCALAPPDATA", "XDG_CONFIG_HOME", "XDG_DATA_HOME"):
        monkeypatch.setenv(name, str(home / name))
    monkeypatch.setattr(torch.cuda, "available", False)
    monkeypatch.setattr(shutdown, "requested", False)
    handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    yield
    for sig, handler in handlers.items():
        signal.signal(sig, handler)


@pytest.fixture
def work(tmp_path, monkeypatch):
    """An empty working folder, which is also the current folder."""
    monkeypatch.chdir(tmp_path)
    return tmp_path


@pytest.fixture
def photos(work):
    folder = work / "photos"
    folder.mkdir()
    return folder


@pytest.fixture(scope="session")
def _running_server():
    server = StandInServer()
    yield server
    server.close()


@pytest.fixture
def server(_running_server):
    """The stand-in model server, as it is when freshly started."""
    _running_server.kind = "llama.cpp"
    _running_server.reset()
    return _running_server


@pytest.fixture
def engine_name():
    """The engine that ``run`` uses. Tests that should hold for both set it to each in turn."""
    return "server"


@pytest.fixture
def run(work, server, engine_name):
    """Run the renamer's command line and return its exit code."""

    def _run(*args):
        args = [str(arg) for arg in args]
        needs_engine = {"--input", "--probe", "--list-models"} & set(args)
        if "--engine" not in args and needs_engine:
            args += ["--engine", engine_name]
        if args[-2:] == ["--engine", "server"] and "--server" not in args:
            args += ["--server", server.url]
        return cli.main(args)

    return _run


@pytest.fixture
def stop_after():
    """Press Ctrl+C once the given number of captions has been generated."""

    def _stop_after(count):
        def press(generated):
            if generated == count:
                shutdown.handle_signal(signal.SIGINT, None)

        shutdown.requested = False
        transformers.on_generate = press if count else None

    return _stop_after


@pytest.fixture
def proposed(run, photos, work):
    """Three photos and the untouched CSV proposed for them."""
    for name, colour in (("a.png", "red"), ("b.png", "green"), ("c.png", "blue")):
        make_image(photos / name, colour)
    run("--input", photos)
    return read_rows(work / "proposals.csv")
