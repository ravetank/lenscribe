# Lenscribe

Rename images by their content using a local vision-language model.

## Status

Lenscribe is being prepared for a polished public open-source release with:

- preview-first renaming
- editable CSV review before apply
- undo logging
- local model inference
- optional desktop GUI

## Planned main files

Copy your real implementation files into the repository root or package layout next:

- `rename_by_content.py`
- `qwen_renamer_tkinter_gui.py`

## Repository layout

```text
Lenscribe/
├── .github/
│   ├── ISSUE_TEMPLATE/
│   │   ├── bug_report.md
│   │   ├── config.yml
│   │   └── feature_request.md
│   ├── labels.yml
│   ├── pull_request_template.md
│   └── workflows/
│       └── ci.yml
├── assets/
│   └── screenshots/
├── docs/
│   ├── architecture.md
│   ├── release-checklist.md
│   └── roadmap.md
├── scripts/
├── src/
│   └── lenscribe/
├── tests/
├── .editorconfig
├── .gitattributes
├── .gitignore
├── CHANGELOG.md
├── CODE_OF_CONDUCT.md
├── CONTRIBUTING.md
├── LICENSE
├── NOTICE
├── README.md
├── SECURITY.md
└── pyproject.toml
```

## Suggested next moves

1. Copy in your main implementation files
2. Review `pyproject.toml`
3. Replace placeholder author metadata
4. Commit the bootstrap
5. Create the GitHub repo
6. Push `main`

## Local setup

### Git Bash on Windows

```bash
python -m venv .venv
source .venv/Scripts/activate
python -m pip install --upgrade pip
pip install -e .[dev]
pytest -q
```

### Linux

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e .[dev]
pytest -q
```

## License

Apache-2.0. See `LICENSE`.
