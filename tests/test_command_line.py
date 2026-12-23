"""The dubframe command, and the promises the window makes about it."""

import re
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from helpers import known_fault

import dubframe
from dubframe.cli import parse_args

GUI = Path(dubframe.__file__).with_name("gui.py")


def test_window_uses_only_flags_the_command_knows(capsys):
    with pytest.raises(SystemExit):
        parse_args(["--help"])
    known = set(re.findall(r"--[a-z][a-z-]+", capsys.readouterr().out))
    used = set(re.findall(r'"(--[a-z][a-z-]+)"', GUI.read_text(encoding="utf-8")))
    assert used
    assert used <= known


def test_installed_command_reports_its_version(work):
    command = Path(sys.executable).with_name("dubframe")
    result = subprocess.run([command, "--version"], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == f"dubframe {dubframe.__version__}"


def test_window_takes_no_other_options(capsys):
    with pytest.raises(SystemExit) as stopped:
        parse_args(["gui", "--recursive"])
    assert stopped.value.code == 2
    assert "gui takes no other options" in capsys.readouterr().err


def test_probe_without_a_graphics_card(run, capsys):
    assert run("--probe") == 0
    assert "CUDA available: False" in capsys.readouterr().out


@known_fault(9, "probe crashes when there is a graphics card", raises=AttributeError)
def test_probe_with_a_graphics_card(run, capsys, monkeypatch):
    monkeypatch.setattr(torch.cuda, "available", True)

    assert run("--probe") == 0
    assert "24.0 GB" in capsys.readouterr().out
