# Dubframe

Rename photos by what is in them, using a vision model on your own computer.

`IMG_4821.JPG` becomes something like `red-barn-in-a-snowy-field__4032x3024.jpg`. Nothing is
renamed until you have seen the new names.

> Dubframe used to be called Lenscribe. This repository still has the old name.

## Status

Not released yet. Work towards v0.1.0 is under way.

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
dubframe --undo rename_log.json              # undo the latest run
dubframe --input ./photos --copy --output-dir ./renamed   # copy instead of rename
dubframe --help                              # everything else
```

A photo that already has the right name is left alone, so you can run Dubframe on a folder again
after adding photos to it.

In `proposals.csv`, change `proposed_name` to pick another name. To leave a photo alone, delete its
row or change `status` to `skipped`.

The whole CSV is checked before the first photo changes. If one row can't be done, nothing is
renamed, and every problem is listed with its row number as a spreadsheet shows it. That covers:

- a blank name, a folder in a name, a changed extension, or a name Windows doesn't allow
- a photo that isn't there, or that is in two rows
- a name that another photo has or gets
- a missing column, a status that isn't known, or a comma that needed quotes

Fix the rows and apply again, or leave them out and rename the others:

```bash
dubframe --apply-csv proposals.csv --skip-bad-rows
```

The window lists the same problems and asks before it leaves rows out.

A new preview never replaces a CSV you edited. The one that was there is kept beside it as
`proposals.old-1.csv`. If you save the CSV from Excel, choose the type "CSV UTF-8".

### Captions are kept

Every finished caption is saved at once, so a stopped run carries on where it was. A photo keeps
its caption when you rename or move it, even to another folder. It gets a new one when the picture
itself changes, or when you change the model, the prompt or the image size. Identical photos are
captioned once.

The captions are in `%LOCALAPPDATA%\Dubframe\captions.db` on Windows and
`~/.local/share/dubframe/captions.db` on Linux, or wherever `--checkpoint` says. The file holds
captions, their settings and a fingerprint of each photo, but no names or pictures. Delete it to
have everything captioned again.

### Undo

Every run is written to `rename_log.db` before any photo changes, so undo works even if the app
or the computer stopped partway. `rename_log.json` beside it is a copy for you to read. Keep both
files for as long as you might want to undo.

- `--undo` reverses the latest run. Run it again to reverse the one before.
- `--undo-run 3` picks a run by its number in `rename_log.json`.
- Undoing a copy run deletes the copies. A copy is kept if you edited it or if its original is
  gone.
- A photo that can't go back is named, with the reason, and nothing is overwritten. Fix the
  reason and undo again to finish.
- Logs from the old scripts still work.

The window keeps its settings in `%APPDATA%\Dubframe` on Windows and `~/.config/dubframe` on
Linux.

## Coming from the old scripts

| Before | Now |
| --- | --- |
| `python rename_by_content.py ...` | `dubframe ...`, with the same options |
| `python qwen_renamer_tkinter_gui.py` | `dubframe gui` |

The CSV keeps its name and columns. Captions in an old `.caption_checkpoint.json` are set aside and
not used, because they went by file name and could end up on the wrong photo. The window reads your
old settings the first time you start it from the folder that holds
`qwen_renamer_gui_config.json`.

## Working on it

[CONTRIBUTING.md](CONTRIBUTING.md) covers the setup and the tests, and
[docs/architecture.md](docs/architecture.md) says which file does what.

## License

Apache-2.0. See `LICENSE`.
