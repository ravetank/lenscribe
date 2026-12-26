"""The window opens, and each button runs a command that works."""

import json
import os
import subprocess
import sys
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
    monkeypatch.setattr(gui.messagebox, "askyesnocancel", lambda *a, **_k: pytest.fail(str(a)))
    monkeypatch.setattr(gui.messagebox, "showerror", lambda *a, **_k: pytest.fail(str(a)))
    monkeypatch.setattr(gui.messagebox, "showwarning", lambda *a, **_k: pytest.fail(str(a)))
    for name, value in fresh.items():
        window.vars[name].set(value)
    window.csv_table.close_editor(commit=False)
    window.csv_rows, window.loaded_csv = [], None
    window.selected_index = window.shown_index = None
    window.search_var.set("")
    window.apply_review_filters()
    window.set_csv_dirty(False)
    window.server_key.set("")
    return window


def finish(window, timeout=60, code=None):
    """Let the window work until the command it started has ended. Returns what it said."""
    deadline = time.monotonic() + timeout
    window.update()
    while window.worker.is_alive() or window.proc is not None:
        assert time.monotonic() < deadline, "the command did not finish"
        window.update()
        time.sleep(0.02)
    said = window.console.text.get("1.0", "end")
    assert code is None or f"exited with code {code}]" in said, said
    return said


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


# ── Another model ────────────────────────────────────────────────────────────


def found(window):
    """Wait until the model list has arrived. Returns the names in it."""
    deadline = time.monotonic() + 20
    while str(window.btn_models["state"]) == "disabled":
        assert time.monotonic() < deadline, "no list came"
        window.update()
        time.sleep(0.02)
    return list(window.model_box["values"])


@pytest.fixture
def tabby(window, server, photos):
    server.kind = "tabbyapi"
    server.offers = ["Qwen3.5-9B-exl3/8.0bpw", "Other-9B-exl3/4.0bpw", "Plain-3B"]
    server.model_path = "/models/Other-9B-exl3/4.0bpw"
    make_image(photos / "a.png")
    window.console.clear()
    window.vars["server"].set(server.url)
    window.vars["input_dir"].set(str(photos))
    return server


def test_the_window_lists_the_models_it_can_use(window, tabby, monkeypatch):
    tabby.key, tabby.admin_key = "normal", "admin"
    window.server_key.set("admin")
    window.find_models()
    assert found(window) == tabby.offers
    assert "Loaded now: Other-9B-exl3/4.0bpw" in window.console.text.get("1.0", "end")

    window.server_key.set("normal")
    window.find_models()
    assert found(window) == ["Other-9B-exl3/4.0bpw"]
    assert "admin key" in window.console.text.get("1.0", "end")

    # The window falls back on the variable, as the command it runs does.
    window.server_key.set("")
    monkeypatch.setenv("DUBFRAME_API_KEY", "admin")
    window.find_models()
    assert found(window) == tabby.offers
    assert not tabby.loads


def test_models_that_cannot_see_are_left_out_of_the_list(window, tabby):
    tabby.kind, tabby.blind = "llama.cpp", ["Plain-3B"]
    window.find_models()
    assert found(window) == tabby.offers[:2]
    assert "can't see photos: Plain-3B" in window.console.text.get("1.0", "end")


@pytest.mark.parametrize(
    ("address", "said"),
    [("127.0.0.1:9", "No model server answers"), ("192.0.2.1", "your photos would leave it")],
)
def test_a_list_that_cannot_be_had_is_explained(window, tabby, address, said):
    window.model_box.configure(values=["from before"])
    window.vars["server"].set(address)
    window.find_models()
    assert found(window) == []
    assert said in window.console.text.get("1.0", "end")


def test_pytorch_has_no_list_of_models(window, tabby, monkeypatch):
    window.vars["engine"].set("transformers")
    monkeypatch.setattr(gui, "ModelServer", lambda *_a, **_k: pytest.fail("it was asked"))
    window.find_models()
    assert "Hugging Face" in window.status_bar_var.get()


@pytest.mark.parametrize("yes", [True, False])
def test_the_window_asks_before_a_model_is_unloaded(window, tabby, photos, monkeypatch, yes):
    asked = []

    def ask(title, question):
        asked.append((title, question))
        return yes

    monkeypatch.setattr(gui.messagebox, "askyesno", ask)
    window.vars["model"].set("Plain-3B")
    window.run_dry_run()
    finish(window, code=0 if yes else 3)
    ((title, question),) = asked
    assert title == "Another model is loaded" and "load Plain-3B instead" in question
    assert tabby.loads == (["Plain-3B"] if yes else [])
    assert (photos / "proposals.csv").exists() is yes


def test_the_model_that_was_picked_reaches_the_command(window, tabby):
    window.vars["model"].set("Plain-3B")
    args = parse_args(window.engine_args())
    assert args.model == "Plain-3B" and not args.replace_model


def test_turning_the_wheel_never_changes_the_model(window):
    window.model_box.configure(values=["one", "two", "three"])
    window.vars["model"].set("two")
    window.vars["verbosity"].set("1")
    boxes = [box for box in window._comboboxes(window.main_tab)]
    assert len(boxes) == 2
    for box in boxes:
        for turn in ({"sequence": "<MouseWheel>", "delta": -120}, {"sequence": "<Button-5>"}):
            box.event_generate(turn.pop("sequence"), **turn)
    window.update()
    assert window.vars["model"].get() == "two"
    assert window.vars["verbosity"].get() == "1"


@pytest.mark.parametrize("theme", ["dark", "light"])
def test_a_list_that_drops_down_has_the_colours_of_the_window(window, theme):
    window.vars["theme"].set(theme)
    window._apply_theme(theme)
    palette = gui.palette_for(theme)
    boxes = window._comboboxes(window)
    assert window.model_box in boxes and len(boxes) >= 3
    for box in boxes:
        drop_down = window.tk.eval(f"ttk::combobox::PopdownWindow {box}")
        colours = [
            str(window.tk.call(f"{drop_down}.f.l", "cget", f"-{name}"))
            for name in ("background", "foreground")
        ]
        assert colours == [palette["input"], palette["fg"]]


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


@pytest.fixture
def edited(run, window, photos):
    """Two photos in a loaded CSV, with one name edited and not saved."""
    make_image(photos / "a.png", "red")
    make_image(photos / "b.png", "green")
    csv_path = photos / "proposals.csv"
    run("--input", photos, "--csv", csv_path)
    window.vars["input_dir"].set(str(photos))
    window.load_csv(csv_path)
    window._handle_table_edit(0, "mine.png")
    assert window.dirty_csv
    return csv_path


def answer(monkeypatch, value):
    """Answer the question about unsaved edits, and return the questions asked."""
    asked = []
    monkeypatch.setattr(
        gui.messagebox, "askyesnocancel", lambda *a, **_k: asked.append(a[1]) or value
    )
    return asked


ACTIONS = [
    "run_dry_run",
    "run_apply_now",
    "run_copy_mode",
    "load_csv_from_current_path",
    "load_csv_from_dialog",
    "on_close",
]


@pytest.fixture
def acted(window, edited, monkeypatch):
    """Collects what an action did, without running it for real."""
    done = []
    monkeypatch.setattr(window, "launch_command", lambda *_a: done.append("run"))
    monkeypatch.setattr(window, "load_csv", lambda _path: done.append("load"))
    monkeypatch.setattr(window, "destroy", lambda: done.append("close"))
    monkeypatch.setattr(gui.filedialog, "askopenfilename", lambda **_k: str(edited))
    return done


@pytest.mark.parametrize("action", ACTIONS)
def test_cancel_keeps_edits_and_stops_the_action(window, edited, acted, monkeypatch, action):
    before = edited.read_bytes()
    asked = answer(monkeypatch, None)
    getattr(window, action)()
    assert len(asked) == 1
    assert acted == []
    assert window.dirty_csv
    assert window.csv_rows[0]["proposed_name"] == "mine.png"
    assert edited.read_bytes() == before


@pytest.mark.parametrize("action", ACTIONS)
def test_yes_saves_edits_before_the_action(window, edited, acted, monkeypatch, action):
    answer(monkeypatch, True)
    getattr(window, action)()
    assert len(acted) == 1
    assert read_rows(edited)[0]["proposed_name"] == "mine.png"


@pytest.mark.parametrize("action", ACTIONS)
def test_no_goes_on_without_saving(window, edited, acted, monkeypatch, action):
    before = edited.read_bytes()
    answer(monkeypatch, False)
    getattr(window, action)()
    assert len(acted) == 1
    assert edited.read_bytes() == before


@pytest.mark.parametrize("action", ACTIONS)
def test_nothing_is_asked_without_edits(window, edited, acted, action):
    window.set_csv_dirty(False)
    getattr(window, action)()
    assert len(acted) == 1


def test_a_failed_save_stops_the_action(window, edited, acted, monkeypatch):
    answer(monkeypatch, True)
    shown = []
    monkeypatch.setattr(gui.messagebox, "showerror", lambda *a, **_k: shown.append(a[1]))

    def refuse(*_a, **_k):
        raise PermissionError("in use")

    monkeypatch.setattr(gui, "replace_file", refuse)
    window.run_dry_run()
    assert acted == []
    assert "still here" in shown[0]
    assert window.dirty_csv
    assert edited.exists()


def test_a_name_typed_but_not_confirmed_is_kept(window, edited, monkeypatch):
    window.set_csv_dirty(False)
    window.select_row(1, source="detail")
    window.selected_vars["proposed_name"].set("typed.png")
    window.select_row(0, source="detail")
    assert window.csv_rows[1]["proposed_name"] == "typed.png"
    assert window.csv_rows[0]["proposed_name"] == "mine.png", "the other row is left alone"
    assert window.selected_vars["proposed_name"].get() == "mine.png"
    table = window.csv_table
    shown = {i: table.tree.set(item, "proposed_name") for item, i in table.item_to_index.items()}
    assert shown == {0: "mine.png", 1: "typed.png"}
    assert window.dirty_csv
    asked = answer(monkeypatch, None)
    window.selected_vars["proposed_name"].set("typed too.png")
    window.on_close()
    assert asked
    assert window.csv_rows[0]["proposed_name"] == "typed too.png"
    assert window.save_csv()
    assert [row["proposed_name"] for row in read_rows(edited)] == ["typed too.png", "typed.png"]


def test_a_filter_does_not_move_a_typed_name_to_another_row(window, edited):
    window.select_row(1, source="detail")
    old = window.csv_rows[0]["proposed_name"]
    window.selected_vars["proposed_name"].set("typed.png")
    window.search_var.set("mine")
    window.change_filters()
    window.update()
    assert window.filtered_indices == [0]
    assert [row["proposed_name"] for row in window.csv_rows] == [old, "typed.png"]
    window.search_var.set("")
    window.change_filters()
    assert len(window.filtered_indices) == 2


def test_an_open_cell_in_the_table_counts_as_an_edit(window, edited):
    window.set_csv_dirty(False)
    table = window.csv_table
    table.edit_widget = tk.Entry(table.tree)
    table.edit_widget.insert(0, "from the cell.png")
    table.editing_item = next(item for item, index in table.item_to_index.items() if index == 1)
    assert window.save_csv()
    assert read_rows(edited)[1]["proposed_name"] == "from the cell.png"


def test_edits_go_to_the_csv_they_came_from(window, edited, work, monkeypatch):
    other = work / "other"
    other.mkdir()
    theirs = other / "proposals.csv"
    theirs.write_text("another folder's names", encoding="utf-8")
    window.vars["input_dir"].set(str(other))
    assert window.vars["csv_path"].get() == str(theirs)

    asked = answer(monkeypatch, None)
    assert not window.save_csv()
    assert window.dirty_csv
    assert str(edited) in asked[0]
    assert str(theirs) in asked[0]

    answer(monkeypatch, True)
    assert window.save_csv()
    assert read_rows(edited)[0]["proposed_name"] == "mine.png"
    assert theirs.read_text(encoding="utf-8") == "another folder's names"

    window.set_csv_dirty(True)
    window.vars["csv_path"].set(str(theirs))
    answer(monkeypatch, False)
    assert window.save_csv()
    assert read_rows(theirs)[0]["proposed_name"] == "mine.png"
    kept = other / "proposals.old-1.csv"
    assert kept.read_text(encoding="utf-8") == "another folder's names"


def test_saving_keeps_a_csv_that_something_else_changed(window, edited):
    edited.write_text("changed in Excel meanwhile", encoding="utf-8")
    assert window.save_csv()
    assert read_rows(edited)[0]["proposed_name"] == "mine.png"
    kept = edited.with_name("proposals.old-1.csv")
    assert kept.read_text(encoding="utf-8") == "changed in Excel meanwhile"
    window._handle_table_edit(0, "again.png")
    assert window.save_csv()
    assert len(list(edited.parent.glob("proposals.old-*"))) == 1, "own saves aren't kept"


def test_saving_keeps_columns_someone_added(window, edited, monkeypatch):
    lines = edited.read_text(encoding="utf-8-sig").splitlines()
    marked = [line + end for line, end in zip(lines, (",notes", ",keep me,", ","), strict=False)]
    marked[1] = lines[1] + ",keep me"
    edited.write_text("\n".join(marked), encoding="utf-8-sig")
    window.load_csv(edited)
    window._handle_table_edit(0, "mine.png")
    assert window.save_csv()
    rows = read_rows(edited)
    assert rows[0]["notes"] == "keep me"
    assert rows[0]["proposed_name"] == "mine.png"


def test_a_csv_that_cannot_be_loaded_changes_nothing(window, edited, work, monkeypatch):
    shown = []
    monkeypatch.setattr(gui.messagebox, "showerror", lambda *a, **_k: shown.append(a[1]))
    bad = work / "bad.csv"
    for contents in (b"", b"source_path;proposed_name;status", b"\xff\xfe\x00s"):
        bad.write_bytes(contents)
        window.load_csv(bad)
    assert len(shown) == 3
    assert window.loaded_csv == edited
    assert window.csv_rows[0]["proposed_name"] == "mine.png"
    assert window.dirty_csv


def test_names_edited_during_a_run_stay(server, window, edited, monkeypatch):
    window.vars["server"].set(server.url)
    answer(monkeypatch, True)
    window.run_dry_run()
    window._handle_table_edit(1, "while it ran.png")
    finish(window, code=0)
    window.update()
    assert window.csv_rows[1]["proposed_name"] == "while it ran.png"
    assert window.dirty_csv
    assert "your edits stay" in window.status_bar_var.get()
    # The run wrote the same path, and that CSV isn't lost by saving either.
    fresh = edited.read_bytes()
    assert window.save_csv()
    assert fresh in [path.read_bytes() for path in edited.parent.glob("proposals.old-*.csv")]


def test_a_finished_run_loads_its_csv(server, window, edited, monkeypatch):
    window.vars["server"].set(server.url)
    answer(monkeypatch, False)
    window.run_dry_run()
    finish(window, code=0)
    window.update()
    assert not window.dirty_csv
    assert window.csv_rows[0]["proposed_name"] != "mine.png"


def test_the_window_can_copy_from_a_reviewed_csv(window, edited, photos):
    before = {name: data for name, data in snapshot(photos).items() if name.endswith(".png")}
    window.vars["copy_mode"].set(True)
    window.run_apply_csv()  # the fixture's yes also saves the edited name
    assert "Applied: 2 | Skipped: 0" in finish(window)
    assert (photos / "renamed_output" / "mine.png").exists()
    after = snapshot(photos)
    assert {name: after.get(name) for name in before} == before


def test_applying_another_csv_leaves_the_edited_one_alone(window, edited, acted, work):
    other = work / "other.csv"
    other.write_bytes(edited.read_bytes())
    window.vars["apply_csv_path"].set(str(other))
    before = edited.read_bytes()
    window.run_apply_csv()
    assert acted == ["run"]
    assert edited.read_bytes() == before
    assert window.dirty_csv


@pytest.mark.parametrize("size", ["1540x1000", "1240x820"])
def test_everything_needed_is_in_view(window, edited, size):
    window.geometry(size)
    window.notebook.select(window.review_tab)
    for _ in range(5):
        window.update()
        time.sleep(0.05)
    if window.winfo_width() < 1240:
        pytest.skip("the screen is too small for the window")
    assert window.proposed_entry.winfo_width() > 200
    assert window.csv_table.winfo_width() > 400
    window.notebook.select(window.main_tab)
    for _ in range(5):
        window.update()
        time.sleep(0.05)
    page = window.main_tab
    assert page.bar.winfo_ismapped() == page.is_cut_off(), "what is cut off can be scrolled to"
    window.geometry("1540x1000")
    window.notebook.select(window.review_tab)


def test_stop_never_ends_a_run_that_was_started_later(server, window, photos, monkeypatch):
    for number, colour in enumerate(("red", "green", "blue")):
        make_image(photos / f"{number}.png", colour)
    window.vars["input_dir"].set(str(photos))
    window.vars["server"].set(server.url)
    server.seconds = 0.5
    later = []
    real_after = window.after

    def after(delay, call=None, *args):
        if delay == 5000:
            return later.append(lambda: call(*args))
        return real_after(delay, call, *args)

    monkeypatch.setattr(window, "after", after)
    window.run_dry_run()
    while not server.requests:
        window.update()
        time.sleep(0.01)
    window.stop_process()
    finish(window, code=130)
    (kill,) = later

    asked = len(server.requests)
    window.run_dry_run()
    while len(server.requests) == asked:
        window.update()
        time.sleep(0.01)
    kill()  # as the timer would, five seconds after Stop
    assert "[force kill]" not in finish(window, code=0)


def test_a_command_that_does_not_stop_is_ended(window, monkeypatch):
    stuck = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    window._force_kill(stuck)
    assert stuck.wait(10) != 0
