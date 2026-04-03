# Contributing

Thanks for contributing to Lenscribe.

## Development setup

### Linux

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e .[dev]
pytest -q
```

### Git Bash on Windows

```bash
python -m venv .venv
source .venv/Scripts/activate
python -m pip install --upgrade pip
pip install -e .[dev]
pytest -q
```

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
