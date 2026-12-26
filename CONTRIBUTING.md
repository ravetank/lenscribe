# Contributing

Thanks for contributing to Dubframe.

## Development setup

You need [uv](https://docs.astral.sh/uv/) and Git. The commands are the same on Windows and
Linux. uv fetches a suitable Python (3.12 or newer) by itself, so none has to be on PATH.

```bash
uv sync --extra dev
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

The tests use stand-ins for PyTorch and the vision model, so they need no GPU and download no
model. The window tests need a screen; on Linux without one, put `xvfb-run -a` in front of the
pytest command. Tests reported as `xfailed` are known faults. Each one names the plan step that fixes it.

## Pull requests

Please keep pull requests focused and include:

- what changed
- why it changed
- how it was tested
- screenshots for GUI changes

## Code guidelines

- keep rename operations preview-first and reversible
- prefer small, focused functions
- document public behavior
- add tests for behavior changes
