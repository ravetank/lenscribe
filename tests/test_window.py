"""The window opens, and each button runs a command that works."""

import json
import os
import time

import pytest
from helpers import make_image, read_rows, snapshot

from dubframe import captions
from dubframe.cli import parse_args
from dubframe.proposals import CSV_FIELDS

tk = pytest.importorskip("tkinter")
gui = pytest.importorskip("dubframe.gui")


def use_settings_in(folder, monkeypatch):
    """Keep the tests away from the real settings of whoever runs them."""
    for name in ("APPDATA", "LOCALAPPDATA", "XDG_CONFIG_HOME", "XDG_DATA_HOME"):
        monkeypatch.setenv(name, str(folder))


@pytest.fixture(scope="module")
def shared_window(tmp_path_factory):
    """One window for the whole file, because the app never opens two in one process."""
    folder = tmp_path_factory.mktemp("window")
    with pytest.MonkeyPatch.context() as monkeypatch:
        use_settings_in(folder / "settings", monkeypatch)
        monkeypatch.chdir(folder)
        try:
            window = gui.App()
        except tk.TclError as error:
            if "CI" in os.environ:
                raise
            pytest.skip(f"no screen to open the window on: {error}")
    window.update()
    fresh = {name: var.get() for name, var in window.vars.items()}
    yield window, fresh
    window.destroy()


@pytest.fixture
def window(shared_window, work, monkeypatch):
    """The window as it is on first start. Answers yes to questions and fails on an error box."""
    window, fresh = shared_window
    use_settings_in(work / "settings", monkeypatch)
    monkeypatch.setattr(gui.messagebox, "askyesno", lambda *_a, **_k: True)
    monkeypatch.setattr(gui.messagebox, "showerror", lambda *a, **_k: pytest.fail(str(a)))
    monkeypatch.setattr(gui.messagebox, "showwarning", lambda *a, **_k: pytest.fail(str(a)))
    for name, value in fresh.items():
        window.vars[name].set(value)
    window.set_csv_dirty(False)
    window.server_key.set("")
    return window


def finish(window, timeout=60):
    """Let the window work until the command it started has ended."""
    deadline = time.monotonic() + timeout
    window.update()
    while window.worker.is_alive() or window.proc is not None:
        assert time.monotonic() < deadline, "the command did not finish"
        window.update()
        time.sleep(0.02)
    return window.console.text.get("1.0", "end")


def test_every_button_runs_a_command_dubframe_accepts(window, photos, monkeypatch):
    assert window.title() == "Dubframe"
    commands = []
    monkeypatch.setattr(window, "launch_command", lambda args, _status: commands.append(args))
    window.vars["input_dir"].set(str(photos))
    (photos / "proposals.csv").write_text(",".join(CSV_FIELDS), encoding="utf-8")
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
    assert probe.engine == dry_run.engine == "server"
    assert probe.server == dry_run.server == "http://127.0.0.1:8080"
    assert dry_run.model is None and not dry_run.allow_remote_server
    assert dry_run.checkpoint.name == "captions.db", "one file for every folder"
    assert dry_run.input == photos and not (dry_run.apply or dry_run.copy)
    assert undo.undo == photos / "rename_log.json"
    assert apply_now.apply
    assert apply_csv.apply_csv == photos / "proposals.csv"
    assert copy.copy and copy.output_dir == photos / "renamed_output"


def test_review_edit_save_apply_and_undo(run, window, photos):
    make_image(photos / "a.png", "red")
    make_image(photos / "b.png", "green")
    before = snapshot(photos)
    csv_path = photos / "proposals.csv"
    run("--input", photos, "--csv", csv_path)
    chosen = "chosen by hand \u5199\u771f.png"

    window.vars["input_dir"].set(str(photos))
    window.vars["verbosity"].set("2")
    window.load_csv(csv_path)
    window._handle_table_edit(0, chosen)
    assert window.save_csv()
    assert read_rows(csv_path)[0]["proposed_name"] == chosen

    window.run_apply_csv()
    output = finish(window)
    assert "Applied: 2 | Skipped: 0" in output
    assert f"Renamed: a.png -> {chosen}" in output
    assert (photos / chosen).exists()
    assert not (photos / "a.png").exists()

    # After a restart the window only knows the folder, and must still find the latest run.
    window.vars["rename_log"].set("")
    window.vars["input_dir"].set(str(photos))
    window.run_undo()
    output = finish(window)
    assert "Restored: 2 | Failed: 0" in output
    after = snapshot(photos)
    assert {name: after.get(name) for name in before} == before


@pytest.fixture
def twelve_bad_names(run, window, photos):
    """A reviewed CSV of 15 photos in which 12 names have a mistake."""
    for number in range(15):
        make_image(photos / f"{number:02}.png")
    csv_path = photos / "proposals.csv"
    run("--input", photos, "--csv", csv_path)
    window.vars["input_dir"].set(str(photos))
    window.load_csv(csv_path)
    for index in range(12):
        window._handle_table_edit(index, "a.exe")
    assert window.save_csv()


@pytest.mark.usefixtures("twelve_bad_names")
@pytest.mark.parametrize("answer", [False, True])
def test_bad_rows_are_shown_before_anything_runs(window, photos, monkeypatch, answer):
    before = snapshot(photos)
    asked = []

    def ask(_title, question, **options):
        assert options["default"] == "no"
        asked.append(question)
        return answer

    monkeypatch.setattr(gui.messagebox, "askyesno", ask)
    window.run_apply_csv()

    (question,) = asked
    assert "Row 2: a.exe must keep the extension .png" in question
    assert "Row 11:" in question and "Row 12:" not in question
    assert "and 2 more, listed in the console" in question
    assert "apply the other 3?" in question
    if answer:
        assert "Applied: 3 | Skipped: 12" in finish(window)
        assert {f"{number:02}.png" for number in range(12)} <= set(snapshot(photos))
    else:
        console = window.console.text.get("1.0", "end")
        assert "Row 13: a.exe must keep the extension .png" in console
        assert "Rows to fix: 12" in window.status_bar_var.get()
        assert snapshot(photos) == before


def test_a_csv_with_no_usable_row_starts_nothing(window, photos, monkeypatch):
    errors = []
    monkeypatch.setattr(gui.messagebox, "showerror", lambda _title, text, **_k: errors.append(text))
    monkeypatch.setattr(window, "launch_command", lambda *_: pytest.fail("a command started"))
    window.vars["apply_csv_path"].set(str(photos / "proposals.csv"))

    (photos / "proposals.csv").write_text("name,status", encoding="utf-8")
    window.run_apply_csv()
    (photos / "proposals.csv").write_text(
        "source_path,proposed_name,status\ngone.png,x.png,ready", encoding="utf-8"
    )
    window.run_apply_csv()

    assert "no column named source_path, proposed_name" in errors[0]
    assert "Row 2: there is no photo at gone.png" in errors[1]
    assert all("No photo was changed" in error for error in errors)


def test_engine_options_reach_the_command(window):
    window.vars["server"].set("http://10.0.0.5:5000")
    window.vars["allow_remote_server"].set(True)
    window.vars["start_server"].set('llama-server -m "a model.gguf"')
    window.vars["model"].set("some-model")
    args = parse_args(window.build_common_args()[len(gui.COMMAND) :])
    assert args.server == "http://10.0.0.5:5000" and args.allow_remote_server
    assert args.start_server == 'llama-server -m "a model.gguf"'
    assert args.model == "some-model" and args.quant is None

    window.vars["engine"].set("transformers")
    args = parse_args(window.build_common_args()[len(gui.COMMAND) :])
    assert (args.engine, args.quant, args.gpu, args.server) == ("transformers", "4bit", 0, None)


def test_dry_run_with_a_server_that_wants_a_key(window, photos, server):
    server.kind, server.key = "tabbyapi", "a-secret-key"
    make_image(photos / "a.png")
    window.vars["input_dir"].set(str(photos))
    window.vars["server"].set(server.url)
    window.server_key.set("a-secret-key")

    window.run_dry_run()
    output = finish(window)

    assert "Ready: 1" in output
    assert window.csv_rows[0]["proposed_name"] == "plain-red-square__64x48.png"
    assert "a-secret-key" not in output
    assert "a-secret-key" not in window.config_path().read_text(encoding="utf-8")


def test_stop_ends_a_slow_run_and_keeps_what_is_done(window, photos, server):
    server.seconds = 0.3
    for index in range(40):
        make_image(photos / f"{index:02}.png", size=(64 + index, 48))
    window.vars["input_dir"].set(str(photos))
    window.vars["server"].set(server.url)
    window.run_dry_run()
    deadline = time.monotonic() + 30
    while len(server.requests) < 10:
        assert time.monotonic() < deadline
        window.update()
        time.sleep(0.02)

    window.stop_process()
    output = finish(window, timeout=20)

    assert "force kill" not in output
    assert "finished captions are kept for the next run" in output
    assert "code 130" in output
    assert 1 <= len(read_rows(photos / "proposals.csv")) < 40


def test_settings_survive_closing_the_window(window, monkeypatch):
    monkeypatch.setattr(window, "destroy", lambda: None)
    window.vars["prompt"].set("name the flower")
    window.on_close()

    window.vars["prompt"].set("")
    window.load_config()
    assert window.vars["prompt"].get() == "name the flower"


def test_settings_of_the_old_scripts_are_picked_up_once(window, work):
    old = work / gui.OLD_CONFIG_FILE
    settings = {
        "prompt": "old",
        "script_path": "gone.py",
        "model": "Qwen/Qwen3-VL-8B-Instruct",
        "max_new_tokens": "32",
        "checkpoint": str(work / ".caption_checkpoint.json"),
    }
    old.write_text(json.dumps(settings), encoding="utf-8")

    window.load_config()
    assert window.vars["prompt"].get() == "old"
    assert window.vars["checkpoint"].get() == str(captions.default_path())
    assert window.vars["model"].get() == "", "a server doesn't know that name"
    assert window.vars["max_new_tokens"].get() == "128"

    window.vars["prompt"].set("new")
    window.save_config()
    window.load_config()
    assert window.vars["prompt"].get() == "new"
    assert json.loads(old.read_text(encoding="utf-8"))["prompt"] == "old"
