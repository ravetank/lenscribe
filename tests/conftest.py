import signal

import pytest
import torch
import transformers

import rename_by_content


@pytest.fixture(autouse=True)
def _clean_state(monkeypatch):
    """Undo what one run of the renamer leaves behind in the process."""
    if torch.__version__ != "stand-in":
        pytest.exit("The tests must load tests/stubs, not a real PyTorch.", returncode=3)
    transformers.reset()
    monkeypatch.setattr(torch.cuda, "available", False)
    monkeypatch.setattr(rename_by_content, "_shutdown_requested", False)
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


@pytest.fixture
def run(work):
    """Run the renamer's command line and return its exit code."""

    def _run(*args):
        return rename_by_content.main([str(arg) for arg in args])

    return _run


@pytest.fixture
def stop_after():
    """Press Ctrl+C once the given number of captions has been generated."""

    def _stop_after(count):
        def press(generated):
            if generated == count:
                rename_by_content._handle_signal(signal.SIGINT, None)

        rename_by_content._shutdown_requested = False
        transformers.on_generate = press if count else None

    return _stop_after
