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
- Undo reverses only the latest run, and undoing again reverses the one before.
- The undo log is now `rename_log.db`, with a readable record of every run in `rename_log.json`.
  Logs from the old scripts still undo, and the original file is kept.
- The window keeps every run in one undo log instead of starting a new file each time.
- Stopping with Ctrl+C exits with code 130, and undoing with a missing log is an error.
- One bad row in an edited CSV stops the run before any photo changes, and every problem is listed
  with its row. Such rows used to be skipped without a word, applied as they were, or stop the run
  partway.
- Captions come from a model server on this computer, such as TabbyAPI or llama.cpp, instead of a
  model loaded with PyTorch. `--server` gives its address. The old way is still there as
  `--engine transformers`, and `--quant` and `--gpu` only go with it.
- The default model is Qwen3.5-9B 8-bit instead of Qwen3-VL-8B. It was chosen after a measured test
  on 99 photos, without the blind comparison. [docs/model-test.md](docs/model-test.md) has the numbers.
- When you name no model and the server has another one loaded, Dubframe uses that one and says so. A
  llama.cpp that holds several models is asked for the default one, and a TabbyAPI without a model
  loads it.
- `--model` picks any model the server has, for each run. When the server can't use it, the run stops
  before the first photo instead of going on with another model.
- `--max-new-tokens` is 128 by default instead of 32.
- Finished captions belong to the contents of a photo and the settings that made them, and are kept
  in one file for every folder. Captions from earlier versions are set aside.
- The CSV needs a `status` column to be applied. A misspelled heading used to make every row ready.
- The CSV holds full paths, so it can be applied from any folder, and opens in Excel with accented
  letters intact.

### Added

- `dubframe --version`.
- `--undo-run N` undoes a chosen run.
- `--list-models` shows the models a server has. The window finds them for its Model list.
- `--replace-model` lets TabbyAPI unload its model for the one a run needs. Without it the run stops
  with exit code 3, and the window asks.
- Several photos are captioned at the same time. `--parallel` says how many.
- `--start-server` starts a model server for the run and stops it afterwards.
- A server on another computer is refused unless `--allow-remote-server` is given.
- `--probe` checks the server, its model and its answers with a small test picture.
- `--skip-bad-rows` applies the rows of a CSV that can be done and lists the others. The window
  offers the same.
- Names can be passed from photo to photo in one CSV, in any row order.
- A blind test on your own photos, `tools/compare_models.py`, to compare models.
- `--apply-csv` can go with `--copy`, to copy from an edited CSV. The window offered this, but the
  command refused it. Photos that already have the right name are copied too.

### Fixed

- Undo works after a crash or a kill partway through a run.
- A new photo under an old file name no longer gets the old photo's caption. A new model, prompt or
  image size now gives new captions, and a renamed or moved photo keeps the one it has.
- A crash no longer loses the last few captions.
- A run stops when the server's model changes partway through, and keeps no caption from the other
  model. Models in TabbyAPI folders of the same name, such as `4.0bpw`, no longer share captions.
- The lists that drop down in the window are dark in the dark theme, and turning the mouse wheel over
  one no longer changes what is picked.
- `--probe` no longer crashes when there is a graphics card.
- The window's Stop button ends a run cleanly on Windows, and keeps what is done.
- A photo that already has the right name keeps it. It used to get `__2` added, and lose it again
  on the next run.
- The window no longer loses edited names. It asks before a new run, another CSV or closing would
  replace them, counts a name that was typed but not confirmed, and saves to the CSV they came from.
- A run started within five seconds of pressing Stop is no longer cut off.
- Saving in the window keeps extra columns, and keeps a copy of a CSV that another program changed.
- The box for the new name was squeezed out of view, and the Main tab was cut off in a low window.
- Copies in an output folder inside the photo folder are no longer captioned as new photos.
- A second preview no longer overwrites an edited CSV. The earlier one is kept beside it.
- A CSV saved by Excel as "CSV UTF-8" can be applied.
- A name in a CSV can no longer put a photo in another folder or change its extension.
- Changing only the case of a name works on Windows.
- Undo removes copies. It used to refuse every one.
- Undo works from any folder, can be finished later, and finds the latest run after the window is
  restarted.
- Ctrl+C while captioning no longer goes on to rename what was captioned.
- A damaged undo log is kept and reported instead of being replaced.
- Undo, applying a CSV and `--help` no longer need PyTorch. Captioning without it says what is
  missing.
- `--help` and other piped output no longer crash on Windows when a letter is missing from its old
  code page. The window shows file names in any language.
