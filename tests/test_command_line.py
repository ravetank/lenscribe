"""The dubframe command, and the promises the window makes about it."""

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import torch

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


def test_output_survives_an_old_windows_code_page(work):
    """A piped command on Windows writes in a code page that lacks many letters."""
    missing = "missing \u5199\u771f.csv"
    env = {**os.environ, "PYTHONIOENCODING": "cp1252"}
    for options, code in ((["--help"], 0), (["--apply-csv", missing], 2)):
        command = [sys.executable, "-m", "dubframe", *options]
        result = subprocess.run(
            command, capture_output=True, encoding="cp1252", env=env, timeout=60
        )
        assert result.returncode == code
        assert "Traceback" not in result.stderr
    assert r"\u5199" in result.stderr


def test_window_takes_no_other_options(capsys):
    with pytest.raises(SystemExit) as stopped:
        parse_args(["gui", "--recursive"])
    assert stopped.value.code == 2
    assert "gui takes no other options" in capsys.readouterr().err


def test_probe_of_the_old_engine_without_a_graphics_card(run, capsys):
    assert run("--probe", "--engine", "transformers") == 0
    assert "CUDA available: False" in capsys.readouterr().out


def test_probe_of_the_old_engine_with_a_graphics_card(run, capsys, monkeypatch):
    monkeypatch.setattr(torch.cuda, "available", True)

    assert run("--probe", "--engine", "transformers") == 0
    assert "24.0 GB" in capsys.readouterr().out


@pytest.mark.parametrize(
    "options",
    [
        ["--quant", "4bit"],
        ["--gpu", "0"],
        ["--engine", "transformers", "--server", "http://127.0.0.1:1"],
        ["--engine", "transformers", "--parallel", "2"],
        ["--engine", "transformers", "--allow-remote-server"],
        ["--parallel", "0"],
        ["--max-new-tokens", "0"],
    ],
    ids=" ".join,
)
def test_options_that_would_do_nothing_are_refused(options, capsys):
    with pytest.raises(SystemExit) as stopped:
        parse_args(options)
    assert stopped.value.code == 2
    assert "Traceback" not in capsys.readouterr().err
