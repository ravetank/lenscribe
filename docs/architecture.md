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
| `checkpoint.py` | Saves finished captions, so an interrupted run can carry on |
| `shutdown.py` | Lets Ctrl+C stop a run after the photo it is on |

A run goes scan, caption, propose, write the CSV, and stops there. Applying the CSV and undoing
are separate runs, and neither loads the model.
