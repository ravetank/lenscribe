"""The window opens, and each button runs a command that works."""

import json
import os
import time

import pytest
from helpers import make_image, read_rows, snapshot

from dubframe.cli import parse_args

tk = pytest.importorskip("tkinter")
gui = pytest.importorskip("dubframe.gui")


@pytest.fixture
def settings(tmp_path, monkeypatch):
    """Keep the tests away from the real settings of whoever runs them."""
    monkeypatch.setenv("APPDATA", str(tmp_path / "settings"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "settings"))
    return gui.settings_folder() / gui.CONFIG_FILE


@pytest.fixture
def open_window(work, settings, monkeypatch):
    """Open the window, answer yes to its questions and fail on any error box."""
    monkeypatch.setattr(gui.messagebox, "askyesno", lambda *_a, **_k: True)
    monkeypatch.setattr(gui.messagebox, "showerror", lambda *a, **_k: pytest.fail(str(a)))
    opened = []

    def _open():
        try:
            window = gui.App()
        except tk.TclError as error:
            if "CI" in os.environ:
                raise
            pytest.skip(f"no screen to open the window on: {error}")
        opened.append(window)
        window.update()
        return window

    yield _open
    for window in opened:
        window.destroy()


def finish(window, timeout=60):
    """Let the window work until the command it started has ended."""
    deadline = time.monotonic() + timeout
    window.update()
    while window.worker.is_alive() or window.proc is not None:
        assert time.monotonic() < deadline, "the command did not finish"
        window.update()
        time.sleep(0.02)
    return window.console.text.get("1.0", "end")


def test_every_button_runs_a_command_dubframe_accepts(open_window, photos, monkeypatch):
    window = open_window()
    assert window.title() == "Dubframe"
    commands = []
    monkeypatch.setattr(window, "launch_command", lambda args, _status: commands.append(args))
    window.vars["input_dir"].set(str(photos))
    (photos / "proposals.csv").write_text("", encoding="utf-8")
    (photos / "rename_log.json").write_text("[]", encoding="utf-8")

    window.run_probe()
    window.run_dry_run()
    window.run_undo()
    window.run_apply_now()
    window.run_apply_csv()
    window.run_copy_mode()

    assert len(commands) == 6
    start = len(gui.COMMAND)
    assert all(command[:start] == gui.COMMAND for command in commands)
    probe, dry_run, undo, apply_now, apply_csv, copy = (parse_args(c[start:]) for c in commands)
    assert probe.probe
    assert dry_run.input == photos and not (dry_run.apply or dry_run.copy)
    assert undo.undo == photos / "rename_log.json"
    assert apply_now.apply
    assert apply_csv.apply_csv == photos / "proposals.csv"
    assert copy.copy and copy.output_dir == photos / "renamed_output"


def test_review_edit_save_apply_and_undo(run, open_window, photos):
    make_image(photos / "a.png", "red")
    make_image(photos / "b.png", "green")
    before = snapshot(photos)
    csv_path = photos / "proposals.csv"
    run("--input", photos, "--csv", csv_path)

    window = open_window()
    window.vars["input_dir"].set(str(photos))
    window.load_csv(csv_path)
    window._handle_table_edit(0, "chosen by hand.png")
    assert window.save_csv()
    assert read_rows(csv_path)[0]["proposed_name"] == "chosen by hand.png"

    window.run_apply_csv()
    output = finish(window)
    assert "Applied: 2 | Skipped: 0" in output
    assert (photos / "chosen by hand.png").exists()
    assert not (photos / "a.png").exists()

    window.run_undo()
    output = finish(window)
    assert "Restored: 2 | Failed: 0" in output
    after = snapshot(photos)
    assert {name: after.get(name) for name in before} == before


def test_settings_survive_closing_the_window(open_window, settings):
    window = open_window()
    window.vars["prompt"].set("name the flower")
    window.on_close()
    window.destroy = lambda: None  # already closed

    assert json.loads(settings.read_text(encoding="utf-8"))["prompt"] == "name the flower"
    assert open_window().vars["prompt"].get() == "name the flower"


def test_settings_of_the_old_scripts_are_picked_up_once(open_window, settings, work):
    old = work / gui.OLD_CONFIG_FILE
    old.write_text(json.dumps({"prompt": "old", "script_path": "gone.py"}), encoding="utf-8")

    window = open_window()
    assert window.vars["prompt"].get() == "old"

    window.vars["prompt"].set("new")
    window.save_config()
    assert open_window().vars["prompt"].get() == "new"
    assert json.loads(old.read_text(encoding="utf-8"))["prompt"] == "old"
