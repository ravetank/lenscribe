"""The command line, and the promises the GUI makes about it."""

import ast
import re
from pathlib import Path

import pytest
import torch
from helpers import known_fault

import rename_by_content

GUI = Path(__file__).parent.parent / "qwen_renamer_tkinter_gui.py"


def gui_constant(name):
    """Read a constant from the GUI file, which needs Tkinter to import."""
    for node in ast.parse(GUI.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and node.targets[0].id == name:
            return ast.literal_eval(node.value)
    raise LookupError(name)


def test_gui_and_command_line_agree(capsys):
    assert gui_constant("BACKEND_CSV_COLUMNS") == rename_by_content.CSV_FIELDS
    assert gui_constant("BACKEND_DEFAULT_MODEL") == rename_by_content.DEFAULT_MODEL

    with pytest.raises(SystemExit):
        rename_by_content.parse_args(["--help"])
    help_text = capsys.readouterr().out
    known = set(re.findall(r"--[a-z][a-z-]+", help_text))
    used = set(re.findall(r'"(--[a-z][a-z-]+)"', GUI.read_text(encoding="utf-8")))
    assert used
    assert used <= known


def test_probe_without_a_graphics_card(run, capsys):
    assert run("--probe") == 0
    assert "CUDA available: False" in capsys.readouterr().out


@known_fault(9, "probe crashes when there is a graphics card", raises=AttributeError)
def test_probe_with_a_graphics_card(run, capsys, monkeypatch):
    monkeypatch.setattr(torch.cuda, "available", True)

    assert run("--probe") == 0
    assert "24.0 GB" in capsys.readouterr().out
