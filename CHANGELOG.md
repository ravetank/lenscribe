# Changelog

All notable changes to this project will be documented in this file.

## [Unreleased]

### Changed

- Renamed from Lenscribe to Dubframe.
- One installable package with one command, `dubframe`, replaces `rename_by_content.py` and
  `qwen_renamer_tkinter_gui.py`. The options are the same, and `dubframe gui` opens the window.
- The window keeps its settings in the user's own settings folder instead of beside the script,
  and starts from the old settings file when it finds one in the current folder.
- The window no longer asks for a script and a Python program, because it runs the installed
  command.
- Python 3.12 or newer is required.

### Added

- `dubframe --version`.

### Fixed

- Undo, applying a CSV and `--help` no longer need PyTorch. Captioning without it says what is
  missing.
- `--help` and other piped output no longer crash on Windows when a letter is missing from its old
  code page. The window shows file names in any language.
