# Architecture

Dubframe is one package, `src/dubframe`, with one command, `dubframe`.

| File | What it does |
| --- | --- |
| `cli.py` | Reads the options and runs the chosen action |
| `gui.py` | The window. Every button starts the `dubframe` command as a separate process |
| `pipeline.py` | Finds the photos, captions each one and proposes a name |
| `engine.py` | Loads the vision model. The only file that imports the AI libraries |
| `names.py` | Turns a caption into a safe, unique file name |
| `proposals.py` | The proposed names, and the CSV they are reviewed in |
| `changes.py` | Renames, copies and undoes. The only file that changes photos on disk |
| `journal.py` | Records every change before it happens, in `rename_log.db`, with a readable copy in `rename_log.json` |
| `checkpoint.py` | Saves finished captions, so an interrupted run can carry on |
| `shutdown.py` | Lets Ctrl+C stop a run after the photo it is on |

A run goes scan, caption, propose, write the CSV, and stops there. Applying the CSV and undoing
are separate runs, and neither loads the model.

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
