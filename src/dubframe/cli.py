"""The ``dubframe`` command.

Workflow:
    1. Dry-run (default):  generates proposals.csv for human review.
    2. Edit the CSV:       delete rows or tweak proposed_name as needed.
    3. Apply:              --apply renames in-place; --apply-csv checks an edited CSV from
                           start to end, then applies it.

``dubframe gui`` opens the window, which runs this same command for every action.
"""

from __future__ import annotations

import argparse
import logging
import signal
import sqlite3
import sys
from pathlib import Path

from . import __version__, captions, shutdown
from .captions import CaptionsError
from .changes import execute_renames, undo_run
from .checks import check_csv
from .journal import JournalError
from .proposals import CsvError, write_csv

log = logging.getLogger(__name__)

DEFAULT_MODEL = "Qwen/Qwen3-VL-8B-Instruct"

# The exit code a shell expects after Ctrl+C.
STOPPED = 130

AI_LIBRARIES = ("torch", "torchvision", "transformers", "qwen_vl_utils")


def configure_logging(verbosity: int, log_file: Path | None = None) -> None:
    level = {0: logging.WARNING, 1: logging.INFO}.get(verbosity, logging.DEBUG)
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stderr)]
    if log_file:
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))
    logging.basicConfig(
        level=level,
        format="%(asctime)s  %(levelname)-8s  %(message)s",
        datefmt="%H:%M:%S",
        handlers=handlers,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="dubframe",
        description="Rename images by visual content with Qwen3-VL.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Typical workflow:\n"
            "  %(prog)s --input ./photos -v              # dry-run, generates CSV\n"
            "  # review / edit proposals.csv\n"
            "  %(prog)s --apply-csv proposals.csv         # apply edited CSV\n"
            "  %(prog)s --undo rename_log.json            # oops, undo the latest run\n"
            "\n"
            "Or do all of it in a window:\n"
            "  %(prog)s gui\n"
        ),
    )
    p.add_argument(
        "command",
        nargs="?",
        choices=["gui"],
        help="Open the window. It takes no other options.",
    )
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")

    g_input = p.add_argument_group("input")
    g_input.add_argument(
        "--input",
        type=Path,
        default=Path("."),
        metavar="DIR",
        help="Folder to scan (default: current directory).",
    )
    g_input.add_argument("--recursive", action="store_true", help="Recurse into subfolders.")
    g_input.add_argument(
        "--limit",
        type=int,
        default=0,
        metavar="N",
        help="Process only the first N images (0 = unlimited).",
    )

    g_model = p.add_argument_group("model")
    g_model.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        metavar="ID",
        help=f"Hugging Face model ID (default: {DEFAULT_MODEL}).",
    )
    g_model.add_argument(
        "--max-new-tokens",
        type=int,
        default=32,
        metavar="N",
        help="Max generated tokens (default: 32).",
    )
    g_model.add_argument(
        "--quant",
        choices=["none", "8bit", "4bit"],
        default="4bit",
        help="bitsandbytes quantization (default: 4bit).",
    )
    g_model.add_argument(
        "--prompt",
        type=str,
        default=None,
        metavar="TEXT",
        help="Override the default captioning prompt.",
    )
    g_model.add_argument(
        "--max-pixels",
        type=int,
        default=3211264,
        metavar="N",
        help="Max image pixels for vision encoder (default: 3211264 ≈ 1792×1792). "
        "4096 patches × 28×28. Comfortable with 4bit quant on 24GB VRAM.",
    )
    g_model.add_argument(
        "--gpu",
        type=int,
        default=0,
        metavar="ID",
        help="CUDA device index to pin model to (default: 0). "
        "Prevents device_map='auto' from splitting across multiple GPUs.",
    )
    g_model.add_argument(
        "--prefetch",
        type=int,
        default=4,
        metavar="N",
        help="CPU preprocess queue depth (default: 4). "
        "Higher values can better overlap CPU decode with GPU inference.",
    )

    g_output = p.add_argument_group("output")
    g_output.add_argument(
        "--csv",
        type=Path,
        default=Path("proposals.csv"),
        metavar="FILE",
        help="CSV preview path (default: proposals.csv).",
    )
    g_output.add_argument(
        "--include-filesize",
        action="store_true",
        help="Append approximate file size like 3.4mb to stem.",
    )
    g_output.add_argument(
        "--max-slug-length",
        type=int,
        default=90,
        metavar="N",
        help="Maximum character length for the caption slug (default: 90).",
    )

    g_action = p.add_argument_group("actions (mutually exclusive)")
    gx = g_action.add_mutually_exclusive_group()
    gx.add_argument(
        "--apply", action="store_true", help="Rename files in-place (default is dry-run)."
    )
    gx.add_argument(
        "--apply-csv",
        type=Path,
        default=None,
        metavar="FILE",
        help="Apply renames from a previously generated (and optionally edited) CSV. "
        "One bad row stops the run before any photo changes.",
    )
    gx.add_argument(
        "--copy",
        action="store_true",
        help="Copy renamed files to --output-dir instead of renaming.",
    )
    gx.add_argument(
        "--undo",
        type=Path,
        default=None,
        metavar="LOG",
        help="Undo the latest run in a rename log.",
    )
    gx.add_argument("--probe", action="store_true", help="Print environment info and exit.")

    g_csv = p.add_argument_group("applying a CSV")
    g_csv.add_argument(
        "--skip-bad-rows",
        action="store_true",
        help="With --apply-csv, leave out the rows that can't be done and apply the others.",
    )

    g_undo = p.add_argument_group("undo")
    g_undo.add_argument(
        "--undo-run",
        type=int,
        default=None,
        metavar="N",
        help="With --undo, undo run N instead of the latest one.",
    )

    g_copy = p.add_argument_group("copy mode")
    g_copy.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        metavar="DIR",
        help="Destination for --copy mode (required with --copy).",
    )

    g_misc = p.add_argument_group("misc")
    g_misc.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        metavar="FILE",
        help="Where finished captions are kept, for every folder (default: "
        f"{str(captions.default_path()).replace('%', '%%')}).",
    )
    g_misc.add_argument(
        "--rename-log",
        type=Path,
        default=Path("rename_log.json"),
        metavar="FILE",
        help="Where to record changes for undo (default: rename_log.json). "
        "The journal itself is the .db file beside it.",
    )
    g_misc.add_argument(
        "-v",
        "--verbose",
        action="count",
        default=0,
        help="Increase verbosity (-v info, -vv debug).",
    )
    g_misc.add_argument(
        "--log-file",
        type=Path,
        default=None,
        metavar="FILE",
        help="Also write log messages to this file.",
    )

    argv = sys.argv[1:] if argv is None else argv
    args = p.parse_args(argv)

    if args.command == "gui" and len(argv) > 1:
        p.error("gui takes no other options; set them in the window")

    if args.skip_bad_rows and not args.apply_csv:
        p.error("--skip-bad-rows needs --apply-csv")

    if args.undo_run is not None and not args.undo:
        p.error("--undo-run needs --undo")

    if args.copy and not args.output_dir:
        p.error("--copy requires --output-dir")

    return args


def settings_of(args: argparse.Namespace) -> dict:
    """The options of this run, for its record."""
    return {
        name: str(value) if isinstance(value, Path) else value
        for name, value in vars(args).items()
        if value is not None and name != "command"
    }


def apply_csv(args: argparse.Namespace) -> int:
    """Check the whole CSV, and change photos only when every row can be done."""
    checked = check_csv(args.apply_csv, args.output_dir if args.copy else None)
    say = log.warning if args.skip_bad_rows else log.error
    for number, problem in checked.problems:
        say("Row %d: %s", number, problem)
    if checked.problems and not args.skip_bad_rows:
        log.error(
            "No photo was changed, because %d of the rows in %s can't be done. Fix them, or add "
            "--skip-bad-rows to apply only the others.",
            checked.bad_rows,
            args.apply_csv,
        )
        return 2

    success, skipped = execute_renames(
        checked.ready,
        args.rename_log,
        copy_mode=args.copy,
        output_dir=args.output_dir,
        settings=settings_of(args),
    )
    print(f"Applied: {success} | Skipped: {skipped + checked.bad_rows}")
    if not checked.ready:
        print("There was nothing to apply.")
    return STOPPED if shutdown.requested else 0


def open_window() -> int:
    try:
        from .gui import main as run_window
    except ModuleNotFoundError as exc:
        if exc.name not in ("tkinter", "_tkinter"):
            raise
        print("The window needs Tkinter, which this Python doesn't have.", file=sys.stderr)
        return 2
    run_window()
    return 0


def load_engine():
    """Import the engine only when a caption is needed, so apply and undo work without it."""
    try:
        from . import engine
    except ModuleNotFoundError as exc:
        if exc.name not in AI_LIBRARIES:
            raise
        log.error(
            "Captioning needs %s, which is not installed. The README's Install section "
            "lists the AI libraries. Applying a CSV and undo work without them.",
            exc.name,
        )
        return None
    return engine


def keep_output_printable() -> None:
    """Escape what the screen or pipe can't show, instead of crashing on it.

    On Windows a piped stream uses an old code page, where many letters don't exist.
    """
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="backslashreplace")


def main(argv: list[str] | None = None) -> int:
    try:
        return run(argv)
    except (JournalError, CsvError, CaptionsError) as exc:
        log.error("%s. No photo was changed.", exc)
        return 2
    except sqlite3.Error as exc:
        log.error(
            "Stopped, because the undo journal can't be written: %s. Undo can still put back "
            "what was changed.",
            exc,
        )
        return 2


def run(argv: list[str] | None = None) -> int:
    keep_output_printable()
    args = parse_args(argv)
    if args.command == "gui":
        return open_window()

    configure_logging(args.verbose, args.log_file)

    # Install signal handlers for graceful shutdown
    signal.signal(signal.SIGINT, shutdown.handle_signal)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, shutdown.handle_signal)

    # ── Probe mode ───────────────────────────────────────────────────────
    if args.probe:
        engine = load_engine()
        return engine.probe_environment() if engine else 2

    # ── Undo mode ────────────────────────────────────────────────────────
    if args.undo:
        restored, failed = undo_run(args.undo, args.undo_run)
        print(f"Restored: {restored} | Failed: {failed}")
        return STOPPED if shutdown.requested else int(failed > 0)

    # ── Apply from CSV ───────────────────────────────────────────────────
    if args.apply_csv:
        if not args.apply_csv.exists():
            log.error("CSV not found: %s", args.apply_csv)
            return 2
        return apply_csv(args)

    # ── Standard pipeline: caption → CSV → optional apply ────────────────
    if not args.input.exists():
        log.error("Input path does not exist: %s", args.input)
        return 2

    if args.checkpoint is None:
        args.checkpoint = captions.default_path()
        for folder in {Path.cwd(), args.input.absolute()}:
            captions.set_aside_if_unusable(folder / captions.OLD_FILE)

    engine = load_engine()
    if engine is None:
        return 2
    from .pipeline import collect_proposals

    model, processor, device = engine.load_model_and_processor(
        args.model, args.quant, args.max_pixels, args.gpu
    )
    proposals = collect_proposals(args, model, processor, device)

    if not proposals:
        print("No images to process.")
        return 0

    try:
        kept = write_csv(args.csv, proposals)
    except OSError as exc:
        log.error(
            "Can't write %s: %s. Close it if another program has it open, then run this again. "
            "Finished captions are kept, and no photo was changed.",
            args.csv,
            exc,
        )
        return 2

    ready = sum(1 for p in proposals if p.status == "ready")
    right = sum(1 for p in proposals if p.status == "same-name")
    errors = sum(1 for p in proposals if p.status == "error")
    print(f"\nWrote preview: {args.csv}")
    if kept:
        print(f"Kept the CSV that was there, in case you had edited it: {kept}")
    print(f"Ready: {ready} | Already right: {right} | Errors: {errors} | Total: {len(proposals)}")

    if shutdown.requested:
        print("Stopped. No photo was changed, and finished captions are kept for the next run.")
        return STOPPED

    if not (args.apply or args.copy):
        print("Dry-run complete. Review the CSV, then re-run with --apply or --apply-csv.")
        return 0

    success, skipped = execute_renames(
        proposals,
        args.rename_log,
        copy_mode=args.copy,
        output_dir=args.output_dir,
        settings=settings_of(args),
    )
    verb = "Copied" if args.copy else "Renamed"
    print(f"{verb}: {success} | Skipped: {skipped - right}")
    return STOPPED if shutdown.requested else 0
