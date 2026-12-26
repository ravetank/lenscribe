"""Where Dubframe keeps its own files, away from the photos."""

from __future__ import annotations

import os
from pathlib import Path


def settings_folder() -> Path:
    """The user's own settings folder, so an upgrade or reinstall keeps the settings."""
    return _folder("APPDATA", ("AppData", "Roaming"), "XDG_CONFIG_HOME", (".config",))


def data_folder() -> Path:
    """For what this computer worked out, such as finished captions."""
    return _folder("LOCALAPPDATA", ("AppData", "Local"), "XDG_DATA_HOME", (".local", "share"))


def _folder(windows: str, windows_default, linux: str, linux_default) -> Path:
    if os.name == "nt":
        return Path(os.environ.get(windows) or Path.home().joinpath(*windows_default)) / "Dubframe"
    return Path(os.environ.get(linux) or Path.home().joinpath(*linux_default)) / "dubframe"
