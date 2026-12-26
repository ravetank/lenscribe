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

Dubframe itself holds no model. It asks a model server on your own computer, so it needs no PyTorch
and no particular graphics card. Use a server you already run, or set one up:

**llama.cpp.** The default model is Qwen3.5-9B 8-bit. Download `Qwen3.5-9B-Q8_0.gguf` and
`mmproj-F16.gguf`, 10.4 GB together, from
[unsloth/Qwen3.5-9B-GGUF](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF), and start it:

```bash
llama-server -m Qwen3.5-9B-Q8_0.gguf --mmproj mmproj-F16.gguf -c 16384 -ngl 99
```

Any other vision model works too, with its own `mmproj` file.
[How the default was chosen](docs/model-test.md) lists the ones that were measured, and what ran on
a smaller card.

It listens on `http://127.0.0.1:8080`, where Dubframe looks by default.

**TabbyAPI.** Set `vision: true` for the model in `config.yml`, and tell Dubframe the address:
`--server http://127.0.0.1:5000`. TabbyAPI wants a key. Put it in the environment variable
`DUBFRAME_API_KEY`, or in the window's Key box. Dubframe never shows it, saves it or logs it.

Then check that it works:

```bash
uv run --no-sync dubframe --probe
```

This sends a small test picture, and tells you which model answered and whether it keeps to the
answer format that Dubframe relies on. Every run makes the same check before the first photo.

### Another model for a run

Every run can use another model. See which ones the server has, and name one:

```bash
dubframe --list-models
dubframe --input ./photos --model Qwen3.5-4B-Q4_K_M
```

In the window, press **Find models** and pick one from the Model list. Leave it blank for the default.

- **llama.cpp** holds several models when you start it with `--models-dir` or `--models-preset`
  instead of a model, and loads the one a run needs. Started with one model, it can't change it.
- **TabbyAPI** holds one at a time, and only changes it for its admin key. Dubframe never unloads a
  model without asking, because another program may be using it. Add `--replace-model`, or say yes
  when the window asks. The new model stays loaded after the run.

If the server can't use the model you named, the run stops before the first photo. If the model
changes during a run, the run stops there, and no caption from the other model is kept. When you
name none and the server has just one loaded, Dubframe uses that one and tells you which it is.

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
dubframe --apply-csv proposals.csv --copy --output-dir ./renamed   # copy, using your edited CSV
dubframe --help                              # everything else
```

Several photos are captioned at the same time, as many as the server allows and at most four.
Choose another number with `--parallel`. If the server stops, finished captions are kept, and the
next run does only the rest.

Dubframe can start the server for you and stop it at the end:

```bash
dubframe --input ./photos --start-server "llama-server -m model.gguf --mmproj mmproj.gguf -c 16384"
```

### Your photos stay on your computer

Photos only go to a server on this computer (`127.0.0.1`, `::1` or `localhost`), straight to it
and never through a proxy. Any other address is refused, unless you add `--allow-remote-server`.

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

The window lists the same problems and asks before it leaves rows out. It also asks before anything
would replace names you edited but didn't save, and saves them to the CSV they came from.

Copying never replaces a file in the output folder. When that folder is inside the photo folder,
pass `--output-dir` for a preview too, as the window does, so the copies aren't taken for new photos.

A new preview never replaces a CSV you edited. The one that was there is kept beside it as
`proposals.old-1.csv`. If you save the CSV from Excel, choose the type "CSV UTF-8".

### Captions are kept

Every finished caption is saved at once, so a stopped run carries on where it was. A photo keeps
its caption when you rename or move it, even to another folder. It gets a new one when the picture
itself changes, or when you change the model, the prompt or the image size. The server says which
model it is using, so switching models there counts too. Identical photos are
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

Captions used to come from a model loaded by the script itself. That still works with
`--engine transformers`, until the two have been [compared on real photos](docs/model-test.md). It
needs PyTorch for your card from [pytorch.org](https://pytorch.org/get-started/locally/), with
`torchvision`, and then
`uv pip install transformers accelerate bitsandbytes qwen-vl-utils`. `--quant` and `--gpu` only go
with this engine, because a model server has its own settings for them.

## Working on it

[CONTRIBUTING.md](CONTRIBUTING.md) covers the setup and the tests, and
[docs/architecture.md](docs/architecture.md) says which file does what.

## License

Apache-2.0. See `LICENSE`.
