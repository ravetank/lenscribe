# Release Checklist

## Before first public push

- [ ] Replace placeholder author name in `pyproject.toml`
- [ ] Replace GitHub URLs in `pyproject.toml`
- [ ] Add `rename_by_content.py`
- [ ] Add `qwen_renamer_tkinter_gui.py`
- [ ] Review `.gitignore`
- [ ] Add at least one screenshot to `assets/screenshots/`
- [ ] Confirm no private logs, caches, checkpoints, or model files are included

## Before v0.1.0

- [ ] Backend CLI is safe and review-first
- [ ] Undo flow is documented
- [ ] README install steps work on Windows and Linux
- [ ] CI passes on Windows and Linux
- [ ] Smoke tests exist
- [ ] Changelog updated

## Before v1.0.0

- [ ] Subcommand-based CLI
- [ ] CSV validation and preflight checks
- [ ] Versioned checkpointing
- [ ] Run manifest and undo logging
- [ ] Performance pass
- [ ] User-facing docs polished
