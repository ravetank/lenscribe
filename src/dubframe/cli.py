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
from contextlib import closing
from pathlib import Path

from . import __version__, captions, shutdown
from .captions import Captions, CaptionsError
from .changes import execute_renames, undo_run
from .checks import check_csv
from .engine import DEFAULT_MODEL, PROMPT, EngineError, ModelInUse
from .journal import JournalError
from .model_server import DEFAULT_SERVER, KEY_VARIABLE, ModelServer, look_up
from .names import NameBook
from .pipeline import find_photos, propose_names
from .proposals import CsvError, write_csv
from .server_engine import ServerEngine

log = logging.getLogger(__name__)

DEFAULT_QUANT = "4bit"
DEFAULT_GPU = 0

# The exit code a shell expects after Ctrl+C.
STOPPED = 130
# Another model is loaded, and --replace-model wasn't given. The window asks about it then.
MODEL_IN_USE = 3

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
        description="Rename photos by what is in them, using a vision model on your computer.",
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

    g_model = p.add_argument_group("captions")
    g_model.add_argument(
        "--engine",
        choices=["server", "transformers"],
        default="server",
        help="Where captions come from: a model server such as TabbyAPI or llama.cpp (default), or "
        "a model loaded here with PyTorch.",
    )
    g_model.add_argument(
        "--model",
        default=None,
        metavar="ID",
        help="Model to use for this run, by a name that --list-models shows. The run stops when "
        f"the server can't use it. Without this, a run uses {DEFAULT_MODEL}, or the model that the "
        "server has loaded when it holds only one. With --engine transformers the default is "
        "Qwen3-VL-8B-Instruct.",
    )
    g_model.add_argument(
        "--max-new-tokens",
        type=int,
        default=128,
        metavar="N",
        help="Longest answer the model may give, in tokens (default: 128).",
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
        help="Largest image size the model gets, in pixels (default: 3211264 ≈ 1792×1792). "
        "Larger photos are shrunk for the model only.",
    )
    g_model.add_argument(
        "--prefetch",
        type=int,
        default=4,
        metavar="N",
        help="Photos to read ahead while the model is busy (default: 4).",
    )

    g_server = p.add_argument_group("with --engine server")
    g_server.add_argument(
        "--server",
        default=None,
        metavar="URL",
        help=f"Address of the model server (default: {DEFAULT_SERVER}, where llama.cpp listens. "
        f"TabbyAPI uses port 5000). A key goes in the environment variable {KEY_VARIABLE}.",
    )
    g_server.add_argument(
        "--start-server",
        default=None,
        metavar="COMMAND",
        help="Command that starts the server. It is used when no server answers, and the server is "
        "stopped at the end.",
    )
    g_server.add_argument(
        "--replace-model",
        action="store_true",
        help="Let TabbyAPI unload the model it has, when this run needs another one. Any other "
        "program that uses that model gets the new one too.",
    )
    g_server.add_argument(
        "--parallel",
        type=int,
        default=None,
        metavar="N",
        help="Photos to caption at the same time (default: what the server allows, up to 4).",
    )
    g_server.add_argument(
        "--allow-remote-server",
        action="store_true",
        help="Allow a server that isn't on this computer. Your photos are sent to it.",
    )

    g_torch = p.add_argument_group("with --engine transformers")
    g_torch.add_argument(
        "--quant",
        choices=["none", "8bit", "4bit"],
        default=None,
        help=f"bitsandbytes quantization (default: {DEFAULT_QUANT}).",
    )
    g_torch.add_argument(
        "--gpu",
        type=int,
        default=None,
        metavar="ID",
        help=f"Graphics card to use (default: {DEFAULT_GPU}).",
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
        "--undo",
        type=Path,
        default=None,
        metavar="LOG",
        help="Undo the latest run in a rename log.",
    )
    gx.add_argument("--probe", action="store_true", help="Check the engine and exit.")
    gx.add_argument(
        "--list-models",
        action="store_true",
        help="Show the models that the server has and exit. Nothing is loaded.",
    )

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
        help="Destination for --copy mode (required with --copy). When it is inside --input, the "
        "copies already in it are never treated as new photos.",
    )
    g_copy.add_argument(
        "--copy",
        action="store_true",
        help="Copy renamed files to --output-dir instead of renaming. Add --apply-csv to copy from "
        "an edited CSV.",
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

    for option, needed in (
        ("server", "server"),
        ("start_server", "server"),
        ("parallel", "server"),
        ("allow_remote_server", "server"),
        ("replace_model", "server"),
        ("list_models", "server"),
        ("quant", "transformers"),
        ("gpu", "transformers"),
    ):
        value = getattr(args, option)
        if value is not None and value is not False and args.engine != needed:
            p.error(f"--{option.replace('_', '-')} only goes with --engine {needed}")

    for option, least in (
        ("parallel", 1),
        ("prefetch", 1),
        ("max_new_tokens", 1),
        ("max_pixels", 1),
    ):
        value = getattr(args, option)
        if value is not None and value < least:
            p.error(f"--{option.replace('_', '-')} must be at least {least}")

    if args.skip_bad_rows and not args.apply_csv:
        p.error("--skip-bad-rows needs --apply-csv")

    if args.undo_run is not None and not args.undo:
        p.error("--undo-run needs --undo")

    if args.copy and (args.apply or args.undo or args.probe or args.list_models):
        p.error("--copy goes alone or with --apply-csv")

    if args.copy and not args.output_dir:
        p.error("--copy requires --output-dir")

    return args


def settings_of(args: argparse.Namespace) -> dict:
    """The options of this run, for its record.

    The command that starts a server is left out, because it can hold a key.
    """
    return {
        name: str(value) if isinstance(value, Path) else value
        for name, value in vars(args).items()
        if value is not None and name not in ("command", "start_server")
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


def load_transformers():
    """Import the PyTorch engine only when it is asked for, so nothing else needs it."""
    try:
        from . import transformers_engine
    except ModuleNotFoundError as exc:
        if exc.name not in AI_LIBRARIES:
            raise
        raise EngineError(
            f"--engine transformers needs {exc.name}, which is not installed. The README lists "
            "the AI libraries. The default engine, a model server, needs none of them"
        ) from exc
    return transformers_engine


def open_engine(args: argparse.Namespace):
    shared = {
        "prompt": args.prompt or PROMPT,
        "max_pixels": args.max_pixels,
        "max_new_tokens": args.max_new_tokens,
    }
    if args.engine == "transformers":
        library = load_transformers()
        if not args.model:
            log.warning(
                "No model was named, so PyTorch uses %s, as earlier versions did. Dubframe's "
                "default, %s, was measured with a model server and not with PyTorch",
                library.DEFAULT_MODEL,
                DEFAULT_MODEL,
            )
        return library.TransformersEngine(
            model=args.model or library.DEFAULT_MODEL,
            quant=args.quant or DEFAULT_QUANT,
            gpu=DEFAULT_GPU if args.gpu is None else args.gpu,
            **shared,
        )
    return ServerEngine(
        args.server or DEFAULT_SERVER,
        model=args.model,
        at_once=args.parallel,
        allow_remote=args.allow_remote_server,
        start_command=args.start_server,
        replace_model=args.replace_model,
        **shared,
    )


def probe(args: argparse.Namespace) -> int:
    """Check that captions will work, and say what was found."""
    if args.engine == "transformers":
        report = load_transformers().environment_report()
    else:
        with closing(open_engine(args)) as engine:
            report = engine.report()
    for name, value in report:
        print(f"{name + ':':<16}{value}")
    return 0


def list_models(args: argparse.Namespace) -> int:
    server = ModelServer(args.server or DEFAULT_SERVER, allow_remote=args.allow_remote_server)
    listing = look_up(server, args.start_server)
    print(f"Models at {server.address.shown}, {listing.kind}:")
    for offer in listing.offers:
        about = [
            text
            for text, holds in (
                ("loaded", offer.loaded),
                ("Dubframe's default", offer.is_default),
                ("can't see photos", offer.sees is False),
            )
            if holds
        ]
        print(f"  {offer.name}" + (f"  ({', '.join(about)})" if about else ""))
    if not listing.offers:
        print("  none")
    if listing.note:
        print(f"\n{listing.note}.")
    return 0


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
    except EngineError as exc:
        if shutdown.requested:
            print("Stopped. No photo was changed.")
            return STOPPED
        log.error("%s. No photo was changed, and finished captions are kept.", exc)
        return MODEL_IN_USE if isinstance(exc, ModelInUse) else 2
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
    signal.signal(signal.SIGTERM, shutdown.handle_signal)
    if hasattr(signal, "SIGBREAK"):  # Ctrl+Break on Windows
        signal.signal(signal.SIGBREAK, shutdown.handle_signal)
    shutdown.watch_input()

    # ── Probe mode ───────────────────────────────────────────────────────
    if args.probe:
        return probe(args)

    if args.list_models:
        return list_models(args)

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

    paths = find_photos(args.input, args.recursive, args.limit, skip=args.output_dir)
    if not paths:
        print("No images to process.")
        return 0

    with (
        closing(open_engine(args)) as engine,
        Captions(args.checkpoint, engine.settings) as finished,
    ):
        proposals = propose_names(
            paths,
            engine,
            finished,
            NameBook(args.input, for_copies=args.copy),
            look_ahead=args.prefetch,
            include_filesize=args.include_filesize,
            max_slug_length=args.max_slug_length,
            show_progress=args.verbose < 2,
        )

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
