# Dubframe

Rename photos by what is in them, using a vision model on your own computer.

`IMG_4821.JPG` becomes something like `red-barn-in-a-snowy-field__4032x3024.jpg`. Nothing is
renamed until you have seen the new names.

> Dubframe used to be called Lenscribe. This repository still has the old name.

## Status

Not released yet. Work towards v0.1.0 is under way, and undo is not finished: if the app is
stopped partway through renaming, that run can't be undone. Until that is fixed, use `--copy`
for photos you care about.

## Install

You need [uv](https://docs.astral.sh/uv/) and Git. The commands are the same on Windows and
Linux. uv fetches a suitable Python (3.12 or newer) by itself, so none has to be on PATH.

```bash
git clone https://github.com/ravetank/lenscribe.git dubframe
cd dubframe
uv sync
uv run --no-sync dubframe --version
```

That is enough to open the window, apply a reviewed CSV and undo.

Writing captions also needs the AI libraries, which are not installed for you, because the right
PyTorch build depends on your graphics card. Get the command for your card from
[pytorch.org](https://pytorch.org/get-started/locally/) and run it as `uv pip install ...`. Keep
`torchvision` in it, because the captions need both. Then:

```bash
uv pip install transformers accelerate bitsandbytes qwen-vl-utils
uv run --no-sync dubframe --probe
```

`--probe` shows whether PyTorch found the card. A later `uv sync` removes these libraries again;
use `uv sync --inexact` to keep them. A lighter engine that needs none of this is planned for
v0.1.0.

## Use

Open the window:

```bash
uv run --no-sync dubframe gui
```

Or work from the command line. Put `uv run --no-sync` in front of these too:

```bash
dubframe --input ./photos -v                 # write proposals.csv, rename nothing
dubframe --apply-csv proposals.csv           # rename, using the CSV as you edited it
dubframe --undo rename_log.json              # put the old names back
dubframe --input ./photos --copy --output-dir ./renamed   # copy instead of rename
dubframe --help                              # everything else
```

In `proposals.csv`, change `proposed_name` to pick another name, or delete a row to leave that
photo alone.

The window keeps its settings in `%APPDATA%\Dubframe` on Windows and `~/.config/dubframe` on
Linux.

## Coming from the old scripts

| Before | Now |
| --- | --- |
| `python rename_by_content.py ...` | `dubframe ...`, with the same options |
| `python qwen_renamer_tkinter_gui.py` | `dubframe gui` |

The CSV, undo log and caption checkpoint keep their names and formats. The window reads your old
settings the first time you start it from the folder that holds
`qwen_renamer_gui_config.json`.

## Working on it

[CONTRIBUTING.md](CONTRIBUTING.md) covers the setup and the tests, and
[docs/architecture.md](docs/architecture.md) says which file does what.

## License

Apache-2.0. See `LICENSE`.
