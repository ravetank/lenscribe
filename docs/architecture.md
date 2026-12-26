# Architecture

Dubframe is one package, `src/dubframe`, with one command, `dubframe`.

| File | What it does |
| --- | --- |
| `cli.py` | Reads the options and runs the chosen action |
| `gui.py` | The window. Every button starts the `dubframe` command as a separate process |
| `pipeline.py` | Finds the photos, captions each one and proposes a name |
| `engine.py` | What every engine has in common: the prompt, and what an engine must offer |
| `server_engine.py` | Gets captions from a model server on this computer. The default |
| `model_server.py` | The connection to that server, and which of its models a run uses |
| `server_process.py` | Starts a model server for one run, and stops it |
| `transformers_engine.py` | The first engine, with PyTorch. The only file that imports the AI libraries |
| `names.py` | Turns a caption into a safe, unique file name |
| `proposals.py` | The proposed names, and the CSV they are reviewed in |
| `checks.py` | Checks an edited CSV from start to end, and puts its renames in an order that works |
| `changes.py` | Renames, copies and undoes. The only file that changes photos on disk |
| `journal.py` | Records every change before it happens, in `rename_log.db`, with a readable copy in `rename_log.json` |
| `captions.py` | Keeps finished captions, by the contents of the photo and the settings |
| `folders.py` | Where the settings and captions are kept |
| `shutdown.py` | Lets Ctrl+C, or the window's Stop button, end a run cleanly |

`tools/compare_models.py` measures models on real photos to choose the default one, and
`tools/judging_page.py` is its page for judging names. They aren't part of the installed app.
[model-test.md](model-test.md) says how to use them.

A run goes scan, caption, propose, write the CSV, and stops there. Applying the CSV and undoing
are separate runs, and neither needs a model.

## Which model is used

`engine.py` has the name of the default model and recognizes it by its file or folder name.

`model_server.py` then settles the model before the first question. A server mostly answers with what
it has loaded and ignores a name it doesn't have, so a run stops rather than trust that. A name can be
the end of a longer one, but a name that fits two models is never guessed at.

- **A llama.cpp with several models** loads the one a request names. The name is always sent.
- **A llama.cpp with one model** can't change it, so another name stops the run.
- **TabbyAPI** has one loaded. With its admin key it lists the others and loads them. It unloads the
  old one first, which another program may be using, so that takes `--replace-model`. Without it the
  command ends with code 3, which the window turns into a question.
- **Any other server** gets the name, and must say in its answer that this model gave it.

When no model is named, a loaded one is used with a warning unless it is the default. When none is
loaded, the default is.

Every answer also has to come from the model that answered the test picture. TabbyAPI only gives the
last folder name there, which can be `4.0bpw` for several models, so the engine compares the whole
path in `/props` after each caption too. That is why the settings of a caption have both `model` and
`model_file`.
- The PyTorch engine keeps Qwen3-VL-8B, the model of the first scripts, and says so. The default was
  measured with a server, never with PyTorch.

## How a model server is used

TabbyAPI and llama.cpp both answer `/v1/chat/completions` in the OpenAI format, so one request
fits both. What to know before changing it:

- The JSON rule must be in the full form: `response_format`, then `json_schema` with `name` and
  `schema`. llama.cpp also documents shorter forms, and a server that doesn't know a form ignores
  it without an error. So every run first asks about a small green picture, with a rule that no
  ordinary answer fits.
- Thinking is switched off, because a model that thinks first can escape the rule.
- `/props` says which model is loaded, whether it has vision and how many requests fit at once.
- `model` is never sent to TabbyAPI, because it can be set to load any model that a request names.
- Connections use `http.client`, which knows no proxies and follows no redirects, so a photo can
  only go to the address that was checked. `localhost` is never looked up.
- A broken connection is tried again three times and then stops the run. An error about one photo
  becomes an error row, and five of those in a row stop the run.

`pipeline.py` prepares photos in one set of threads and asks in another, and gives the results in
the order of the photos. Each caption is saved as soon as it arrives.

The window stops a run by closing the pipe that is the command's standard input, because Windows
can't send Ctrl+C to a command without a console. A wait for the server's answer is cut into short
steps for a similar reason: closing a connection doesn't wake a waiting thread on Windows.

`tests/stand_in_server.py` was written from the source code of both servers. It can't show how
good or fast a real model is.

## When a caption is reused

`captions.py` keys each caption by the SHA-256 of the photo and by everything that shapes the
caption: engine, model, quantization, prompt, image size and length. Options that only shape the
name, such as the longest slug, are left out. A new option that changes what the model says must
be added to those settings, or old captions will be reused wrongly.

## How an edited CSV is checked

`checks.py` reads the whole CSV and looks at the disk, but changes nothing. It returns the renames
that can be done and a list of problems. The command goes on only when that list is empty, or with
`--skip-bad-rows`. The window runs the same check first, so it can show the list and ask.

For a copy, a row marked `same-name` counts too, because a copy is wanted even when the name is right.

The window remembers which CSV its rows came from and what that file held. Saving goes back to that
file, and keeps a copy first if its contents are no longer the ones that were loaded.

When a photo takes the name of another photo in the CSV, the other one is renamed first. Photos
that trade names in a circle are refused, because no order works.

A photo can still disappear, or its name be taken, between the check and its turn. That photo is
skipped, and the journal says why.

## How undo survives a crash

1. The whole plan (every old and new name) is saved to the journal, and is on disk before the
   first photo changes. Each photo's size, date and file number are saved with it.
2. Photos are changed one by one. Confirmations are saved in groups of 50, or once a second.
3. If the app dies, the next run or undo looks at where each unconfirmed photo is and completes
   the journal. Photos are told apart by size, date and file number, because in a chain of renames
   another photo can have either name.

Copies are written under a temporary name and get their real name once complete. Undo deletes a
copy only while its original still exists with the same contents.

The journal is locked while a run is using it. It is an SQLite file, and its `kind` column is
plain text, so other kinds of change can be added later.
