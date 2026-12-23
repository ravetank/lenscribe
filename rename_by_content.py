"""Rename images by visual content using Qwen3-VL.

Workflow:
    1. Dry-run (default):  generates proposals.csv for human review.
    2. Edit the CSV:       delete rows or tweak proposed_name as needed.
    3. Apply:              --apply renames in-place; --apply-csv applies an edited CSV.

Features:
    - Checkpoint/resume: captioning progress saved to JSON; survives crashes.
    - Undo log: every rename logged to JSON for reversal via --undo.
    - Copy mode: --copy writes renamed copies to --output-dir instead of renaming.
    - Graceful shutdown: Ctrl+C saves progress before exiting.
    - VRAM management: cache cleared between images to prevent fragmentation.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import re
import signal
import sys
import time
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from queue import Empty, Full, Queue
from shutil import copy2
from threading import Event, Thread
from typing import Any

import torch
from PIL import Image, ImageOps
from slugify import slugify
from tqdm import tqdm
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

IMAGE_EXTENSIONS = frozenset(
    {
        ".jpg",
        ".jpeg",
        ".png",
        ".webp",
        ".bmp",
        ".gif",
        ".tif",
        ".tiff",
        ".jfif",
    }
)

DEFAULT_MODEL = "Qwen/Qwen3-VL-8B-Instruct"

PROMPT = (
    "Describe this image for use as a filename. "
    "Return exactly one concise lowercase phrase with 4 to 10 words. "
    "Focus only on the main visible subject or scene. "
    "Include text only if it is central and clearly readable. "
    "Do not mention camera terms, artistic commentary, or uncertainty. "
    "Do not say 'image', 'photo', 'picture', 'screenshot', 'showing', or 'featuring' "
    "unless absolutely necessary. "
    "Do not include dimensions, dates, file extensions, quotes, emojis, or sentence punctuation."
)

# ── Logging ──────────────────────────────────────────────────────────────────

log = logging.getLogger("rename_by_content")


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


# ── Data ─────────────────────────────────────────────────────────────────────


@dataclass
class Proposal:
    source: str  # stored as str for JSON/CSV serialization
    caption: str
    stem: str
    width: int
    height: int
    size_bytes: int
    new_name: str
    status: str  # ready | same-name | error | skipped

    @property
    def source_path(self) -> Path:
        return Path(self.source)


@dataclass
class PreparedItem:
    """CPU-side prepared sample for the GPU inference stage."""

    path: Path
    abs_key: str
    width: int
    height: int
    size_bytes: int
    cached_caption: str | None = None
    model_inputs: dict[str, Any] | None = None
    error: str | None = None


# ── CLI ──────────────────────────────────────────────────────────────────────


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Rename images by visual content with Qwen3-VL.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Typical workflow:\n"
            "  %(prog)s --input ./photos -v              # dry-run, generates CSV\n"
            "  # review / edit proposals.csv\n"
            "  %(prog)s --apply-csv proposals.csv         # apply edited CSV\n"
            "  %(prog)s --undo rename_log.json            # oops, revert everything\n"
        ),
    )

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
        help="Apply renames from a previously generated (and optionally edited) CSV.",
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
        help="Reverse renames using a rename log JSON.",
    )
    gx.add_argument("--probe", action="store_true", help="Print environment info and exit.")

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
        default=Path(".caption_checkpoint.json"),
        metavar="FILE",
        help="Checkpoint file for resume (default: .caption_checkpoint.json).",
    )
    g_misc.add_argument(
        "--rename-log",
        type=Path,
        default=Path("rename_log.json"),
        metavar="FILE",
        help="Undo log path (default: rename_log.json).",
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

    args = p.parse_args(argv)

    if args.copy and not args.output_dir:
        p.error("--copy requires --output-dir")

    return args


# ── Environment ──────────────────────────────────────────────────────────────


def probe_environment() -> int:
    print(f"Python:         {sys.version.split()[0]}")
    print(f"Torch:          {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU:            {torch.cuda.get_device_name(0)}")
        print(f"CUDA runtime:   {torch.version.cuda}")
        vram = torch.cuda.get_device_properties(0).total_mem
        print(f"VRAM:           {vram / (1024**3):.1f} GB")
    return 0


# ── File discovery ───────────────────────────────────────────────────────────


def iter_images(root: Path, recursive: bool) -> Iterable[Path]:
    pattern = "**/*" if recursive else "*"
    for path in sorted(root.glob(pattern)):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            yield path


# ── Model loading ────────────────────────────────────────────────────────────


def build_quant_config(mode: str):
    if mode == "none":
        return None
    from transformers import BitsAndBytesConfig

    if mode == "8bit":
        return BitsAndBytesConfig(load_in_8bit=True)
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_quant_type="nf4",
    )


def load_model_and_processor(model_id: str, quant: str, max_pixels: int, gpu: int):
    device = f"cuda:{gpu}" if torch.cuda.is_available() else "cpu"
    log.info(
        "Loading model: %s (quant=%s, max_pixels=%d, device=%s)",
        model_id,
        quant,
        max_pixels,
        device,
    )
    t0 = time.monotonic()

    quantization_config = build_quant_config(quant)

    if torch.cuda.is_available():
        # Pin to a single GPU — prevents accelerate from splitting across cards
        kwargs: dict = {"device_map": {"": device}}
    else:
        kwargs = {"device_map": "cpu"}

    if quantization_config is not None:
        kwargs["quantization_config"] = quantization_config
    else:
        kwargs["dtype"] = torch.float16 if torch.cuda.is_available() else torch.float32

    model = Qwen3VLForConditionalGeneration.from_pretrained(model_id, **kwargs)
    processor = AutoProcessor.from_pretrained(
        model_id,
        min_pixels=4 * 28 * 28,  # 3136 — model default floor
        max_pixels=max_pixels,
    )

    elapsed = time.monotonic() - t0
    log.info("Model loaded in %.1fs", elapsed)
    return model, processor, device


# ── Caption generation ───────────────────────────────────────────────────────

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def strip_thinking_tokens(text: str) -> str:
    """Remove Qwen3 <think>...</think> reasoning blocks from output."""
    return _THINK_RE.sub("", text).strip()


def prepare_caption_inputs(
    processor,
    pil_image: Image.Image,
    prompt: str,
    pin_memory: bool = False,
) -> dict[str, Any]:
    """CPU-side preprocessing: PIL -> model-ready tensors."""
    message = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": pil_image},
                {"type": "text", "text": prompt},
            ],
        }
    ]

    text = processor.apply_chat_template(
        message,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,  # skip reasoning chain — unnecessary for captions
    )

    # process_vision_info extracts PIL images from the message structure.
    # Import here to handle API differences across qwen_vl_utils versions.
    from qwen_vl_utils import process_vision_info

    image_inputs, video_inputs = process_vision_info(message)

    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        return_tensors="pt",
        padding=True,
    )

    prepared: dict[str, Any] = {}
    for key, value in inputs.items():
        if torch.is_tensor(value) and pin_memory and value.device.type == "cpu":
            prepared[key] = value.pin_memory()
        else:
            prepared[key] = value
    return prepared


def generate_caption_from_inputs(
    model,
    processor,
    prepared_inputs: dict[str, Any],
    max_new_tokens: int,
    device: str,
    non_blocking: bool = False,
) -> str:
    """GPU-side inference from already preprocessed tensors."""
    inputs: dict[str, Any] = {}
    for key, value in prepared_inputs.items():
        if torch.is_tensor(value):
            inputs[key] = value.to(device, non_blocking=non_blocking)
        else:
            inputs[key] = value

    with torch.inference_mode():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            repetition_penalty=1.05,
        )

    # Trim input tokens from output
    trimmed = [
        out[len(inp) :] for inp, out in zip(inputs["input_ids"], generated_ids, strict=False)
    ]
    decoded = processor.batch_decode(
        trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0]

    caption = strip_thinking_tokens(decoded).strip()
    return caption


# ── Caption cleaning ─────────────────────────────────────────────────────────


def clean_caption(text: str) -> str:
    text = text.strip().lower()
    # Strip leading/trailing punctuation and dashes (proper Unicode this time)
    text = re.sub(r"^[\-\u2013\u2014:;,.\s]+|[\-\u2013\u2014:;,.\s]+$", "", text)
    # Remove filler phrases
    text = re.sub(r"\b(this|the)\s+image\b", "", text)
    text = re.sub(r"\b(a|an)\s+(photo|picture|image|scene)\s+of\b", "", text)
    text = re.sub(r"\b(showing|featuring|depicting)\b", "", text)
    # Collapse whitespace
    text = re.sub(r"\s+", " ", text).strip()
    return text if text else "unlabeled-image"


def validate_caption(raw: str) -> str:
    """Sanitize and gate the raw model output.

    Returns cleaned caption or a fallback if the output is unusable.
    """
    cleaned = clean_caption(raw)
    word_count = len(cleaned.split())

    # Reject: empty, single-word, or absurdly long (model went off the rails)
    if word_count < 2:
        log.warning("Caption too short (%d words), falling back: %r", word_count, raw)
        return "unlabeled-image"
    if word_count > 25:
        log.warning("Caption too long (%d words), truncating: %r", word_count, raw)
        # Keep first 10 words as a reasonable filename
        cleaned = " ".join(cleaned.split()[:10])

    return cleaned


# ── Filename building ────────────────────────────────────────────────────────


def build_stem(
    caption: str,
    width: int,
    height: int,
    size_bytes: int,
    include_filesize: bool,
    max_slug_length: int,
) -> str:
    slug = slugify(caption, separator="-", lowercase=True, max_length=max_slug_length)
    if not slug:
        slug = "unlabeled-image"
    parts = [slug, f"{width}x{height}"]
    if include_filesize:
        size_mb = size_bytes / (1024 * 1024)
        parts.append(f"{size_mb:.1f}mb")
    return "__".join(parts)


def make_unique_name(
    target_dir: Path,
    stem: str,
    suffix: str,
    reserved: set[str],
) -> str:
    suffix_lower = suffix.lower()
    candidate = f"{stem}{suffix_lower}"
    counter = 2
    while candidate.lower() in reserved or (target_dir / candidate).exists():
        candidate = f"{stem}__{counter}{suffix_lower}"
        counter += 1
    reserved.add(candidate.lower())
    return candidate


def seed_reserved_set(directory: Path) -> set[str]:
    """Pre-populate reserved names from files already in the directory."""
    reserved: set[str] = set()
    if directory.is_dir():
        for entry in directory.iterdir():
            if entry.is_file():
                reserved.add(entry.name.lower())
    return reserved


# ── Checkpoint / resume ──────────────────────────────────────────────────────


def load_checkpoint(path: Path) -> dict[str, str]:
    """Load caption checkpoint: {absolute_image_path: raw_caption}."""
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            log.info("Loaded checkpoint with %d cached captions", len(data))
            return data
        except (json.JSONDecodeError, OSError) as exc:
            log.warning("Corrupt checkpoint, starting fresh: %s", exc)
    return {}


def save_checkpoint(path: Path, data: dict[str, str]) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)  # atomic on POSIX, near-atomic on NTFS


# ── Graceful shutdown ────────────────────────────────────────────────────────

_shutdown_requested = False


def _handle_signal(signum, frame):
    global _shutdown_requested
    if _shutdown_requested:
        # Second Ctrl+C: hard exit
        sys.exit(130)
    _shutdown_requested = True
    log.warning("Shutdown requested — finishing current image, then saving progress...")


# ── Core pipeline ────────────────────────────────────────────────────────────

_PREFETCH_SENTINEL = object()


def _offer_queue_item(
    work_queue: Queue[PreparedItem | object],
    item: PreparedItem | object,
    stop_event: Event,
) -> bool:
    while True:
        if stop_event.is_set():
            return False
        try:
            work_queue.put(item, timeout=0.1)
            return True
        except Full:
            continue


def _preprocess_worker(
    paths: list[Path],
    processor,
    prompt: str,
    checkpoint: dict[str, str],
    work_queue: Queue[PreparedItem | object],
    stop_event: Event,
    pin_memory: bool,
) -> None:
    for path in paths:
        if stop_event.is_set():
            break

        abs_key = str(path.resolve())
        cached_caption = checkpoint.get(abs_key)

        try:
            with Image.open(path) as img:
                img = ImageOps.exif_transpose(img)  # apply EXIF rotation
                img = img.convert("RGB")
                width, height = img.size
                size_bytes = path.stat().st_size

                if cached_caption is not None:
                    item = PreparedItem(
                        path=path,
                        abs_key=abs_key,
                        width=width,
                        height=height,
                        size_bytes=size_bytes,
                        cached_caption=cached_caption,
                    )
                else:
                    model_inputs = prepare_caption_inputs(
                        processor,
                        img,
                        prompt,
                        pin_memory=pin_memory,
                    )
                    item = PreparedItem(
                        path=path,
                        abs_key=abs_key,
                        width=width,
                        height=height,
                        size_bytes=size_bytes,
                        model_inputs=model_inputs,
                    )
        except Exception as exc:
            item = PreparedItem(
                path=path,
                abs_key=abs_key,
                width=0,
                height=0,
                size_bytes=0,
                error=f"{type(exc).__name__}: {exc}",
            )

        if not _offer_queue_item(work_queue, item, stop_event):
            return

    _offer_queue_item(work_queue, _PREFETCH_SENTINEL, stop_event)


def collect_proposals(
    args: argparse.Namespace,
    model,
    processor,
    device: str,
) -> list[Proposal]:
    paths = list(iter_images(args.input, args.recursive))
    if args.limit > 0:
        paths = paths[: args.limit]

    if not paths:
        log.warning("No images found in %s", args.input)
        return []

    log.info("Found %d images to process", len(paths))

    prompt = args.prompt or PROMPT
    checkpoint = load_checkpoint(args.checkpoint)
    checkpoint_snapshot = checkpoint.copy()
    reserved = seed_reserved_set(args.input)
    proposals: list[Proposal] = []
    new_captions = 0
    cached_captions = 0

    prefetch = max(1, args.prefetch)
    pin_memory = torch.cuda.is_available() and device.startswith("cuda")
    work_queue: Queue[PreparedItem | object] = Queue(maxsize=prefetch)
    stop_event = Event()
    producer = Thread(
        target=_preprocess_worker,
        args=(paths, processor, prompt, checkpoint_snapshot, work_queue, stop_event, pin_memory),
        daemon=True,
    )
    producer.start()

    progress = tqdm(total=len(paths), desc="Captioning", unit="img", disable=args.verbose >= 2)

    try:
        while True:
            if _shutdown_requested:
                stop_event.set()

            try:
                work_item = work_queue.get(timeout=0.2)
            except Empty:
                if not producer.is_alive():
                    break
                continue

            if work_item is _PREFETCH_SENTINEL:
                break

            path = work_item.path

            try:
                if work_item.error is not None:
                    raise RuntimeError(work_item.error)

                # Use cached caption or generate fresh
                if work_item.cached_caption is not None:
                    raw_caption = work_item.cached_caption
                    cached_captions += 1
                    log.debug("Cache hit: %s", path.name)
                else:
                    if work_item.model_inputs is None:
                        raise RuntimeError("Missing preprocessed model inputs")

                    raw_caption = generate_caption_from_inputs(
                        model,
                        processor,
                        work_item.model_inputs,
                        args.max_new_tokens,
                        device,
                        non_blocking=pin_memory,
                    )
                    checkpoint[work_item.abs_key] = raw_caption
                    new_captions += 1

                    # Periodic checkpoint save (every 10 new captions)
                    if new_captions % 10 == 0:
                        save_checkpoint(args.checkpoint, checkpoint)

                    # VRAM hygiene
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

                caption = validate_caption(raw_caption)
                stem = build_stem(
                    caption,
                    work_item.width,
                    work_item.height,
                    work_item.size_bytes,
                    args.include_filesize,
                    args.max_slug_length,
                )
                new_name = make_unique_name(path.parent, stem, path.suffix, reserved)
                status = "same-name" if new_name == path.name else "ready"

                proposals.append(
                    Proposal(
                        source=str(path),
                        caption=caption,
                        stem=stem,
                        width=work_item.width,
                        height=work_item.height,
                        size_bytes=work_item.size_bytes,
                        new_name=new_name,
                        status=status,
                    )
                )

            except Exception as exc:
                log.error("Failed on %s: %s", path, exc)
                proposals.append(
                    Proposal(
                        source=str(path),
                        caption=f"ERROR: {exc}",
                        stem="",
                        width=0,
                        height=0,
                        size_bytes=0,
                        new_name=path.name,
                        status="error",
                    )
                )

            progress.update(1)

            if _shutdown_requested:
                log.warning("Shutdown: stopping after %d/%d images", len(proposals), len(paths))
                break
    finally:
        progress.close()
        stop_event.set()
        producer.join(timeout=2.0)

    # Final checkpoint save
    save_checkpoint(args.checkpoint, checkpoint)
    log.info(
        "Captioning complete — %d new, %d cached, %d total",
        new_captions,
        cached_captions,
        len(proposals),
    )
    return proposals


# ── CSV I/O ──────────────────────────────────────────────────────────────────

CSV_FIELDS = [
    "source_path",
    "caption",
    "width",
    "height",
    "size_bytes",
    "proposed_name",
    "status",
]


def write_csv(path: Path, proposals: list[Proposal]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(CSV_FIELDS)
        for p in proposals:
            writer.writerow(
                [
                    p.source,
                    p.caption,
                    p.width,
                    p.height,
                    p.size_bytes,
                    p.new_name,
                    p.status,
                ]
            )
    log.info("Wrote CSV: %s", path)


def read_csv(path: Path) -> list[tuple[Path, str]]:
    """Read an edited proposals CSV. Returns [(source_path, proposed_name), ...]."""
    pairs: list[tuple[Path, str]] = []
    with path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            status = row.get("status", "ready").strip().lower()
            if status not in ("ready",):
                continue
            source = Path(row["source_path"])
            proposed = row["proposed_name"].strip()
            if source.exists() and proposed:
                pairs.append((source, proposed))
    log.info("Loaded %d actionable renames from %s", len(pairs), path)
    return pairs


# ── Rename / copy execution ─────────────────────────────────────────────────


def execute_renames(
    proposals: list[Proposal],
    rename_log_path: Path,
    copy_mode: bool = False,
    output_dir: Path | None = None,
) -> tuple[int, int]:
    """Apply renames (or copies) and write an undo log.

    Returns (success_count, skip_count).
    """
    undo_log: list[dict[str, str]] = []
    success = 0
    skipped = 0

    for p in proposals:
        if p.status != "ready":
            skipped += 1
            continue

        source = p.source_path

        if copy_mode:
            assert output_dir is not None
            target = output_dir / p.new_name
        else:
            target = source.with_name(p.new_name)

        if target.exists():
            log.warning("Target exists, skipping: %s", target)
            skipped += 1
            continue

        try:
            if copy_mode:
                output_dir.mkdir(parents=True, exist_ok=True)
                copy2(source, target)
                log.debug("Copied: %s -> %s", source.name, target)
            else:
                source.rename(target)
                log.debug("Renamed: %s -> %s", source.name, target.name)

            undo_log.append(
                {
                    "original": str(source),
                    "renamed": str(target),
                    "mode": "copy" if copy_mode else "rename",
                }
            )
            success += 1

        except OSError as exc:
            log.error("Failed to %s %s: %s", "copy" if copy_mode else "rename", source, exc)
            skipped += 1

    # Write undo log (append if it already exists)
    existing_log: list = []
    if rename_log_path.exists():
        try:
            existing_log = json.loads(rename_log_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            pass

    existing_log.extend(undo_log)
    rename_log_path.write_text(
        json.dumps(existing_log, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    log.info("Undo log updated: %s (%d entries)", rename_log_path, len(existing_log))

    return success, skipped


def execute_from_csv(
    csv_path: Path,
    rename_log_path: Path,
    copy_mode: bool = False,
    output_dir: Path | None = None,
) -> tuple[int, int]:
    """Apply renames from an edited CSV file."""
    pairs = read_csv(csv_path)
    proposals = [
        Proposal(
            source=str(src),
            caption="",
            stem="",
            width=0,
            height=0,
            size_bytes=0,
            new_name=name,
            status="ready",
        )
        for src, name in pairs
    ]
    return execute_renames(proposals, rename_log_path, copy_mode, output_dir)


def undo_renames(log_path: Path) -> tuple[int, int]:
    """Reverse renames using the undo log. Processes in reverse order."""
    if not log_path.exists():
        log.error("Undo log not found: %s", log_path)
        return 0, 0

    entries = json.loads(log_path.read_text(encoding="utf-8"))
    restored = 0
    failed = 0

    # Process in reverse order to handle any sequential dependencies
    for entry in reversed(entries):
        original = Path(entry["original"])
        renamed = Path(entry["renamed"])
        mode = entry.get("mode", "rename")

        if not renamed.exists():
            log.warning("Renamed file not found, skipping: %s", renamed)
            failed += 1
            continue

        if original.exists():
            log.warning("Original path already occupied, skipping: %s", original)
            failed += 1
            continue

        try:
            if mode == "copy":
                renamed.unlink()
                log.debug("Deleted copy: %s", renamed)
            else:
                renamed.rename(original)
                log.debug("Restored: %s -> %s", renamed.name, original.name)
            restored += 1
        except OSError as exc:
            log.error("Failed to undo %s: %s", renamed, exc)
            failed += 1

    # Clear the undo log after successful reversal
    if failed == 0:
        log_path.unlink(missing_ok=True)
        log.info("Undo complete, log cleared")
    else:
        log.warning("Undo finished with %d failures — log preserved", failed)

    return restored, failed


# ── Entry point ──────────────────────────────────────────────────────────────


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    configure_logging(args.verbose, args.log_file)

    # Install signal handlers for graceful shutdown
    signal.signal(signal.SIGINT, _handle_signal)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle_signal)

    # ── Probe mode ───────────────────────────────────────────────────────
    if args.probe:
        return probe_environment()

    # ── Undo mode ────────────────────────────────────────────────────────
    if args.undo:
        restored, failed = undo_renames(args.undo)
        print(f"Restored: {restored} | Failed: {failed}")
        return 1 if failed else 0

    # ── Apply from CSV ───────────────────────────────────────────────────
    if args.apply_csv:
        if not args.apply_csv.exists():
            log.error("CSV not found: %s", args.apply_csv)
            return 2
        success, skipped = execute_from_csv(
            args.apply_csv,
            args.rename_log,
            copy_mode=args.copy,
            output_dir=args.output_dir,
        )
        print(f"Applied: {success} | Skipped: {skipped}")
        return 0

    # ── Standard pipeline: caption → CSV → optional apply ────────────────
    if not args.input.exists():
        log.error("Input path does not exist: %s", args.input)
        return 2

    model, processor, device = load_model_and_processor(
        args.model, args.quant, args.max_pixels, args.gpu
    )
    proposals = collect_proposals(args, model, processor, device)

    if not proposals:
        print("No images to process.")
        return 0

    write_csv(args.csv, proposals)

    ready = sum(1 for p in proposals if p.status == "ready")
    errors = sum(1 for p in proposals if p.status == "error")
    print(f"\nWrote preview: {args.csv}")
    print(f"Ready: {ready} | Errors: {errors} | Total: {len(proposals)}")

    if not (args.apply or args.copy):
        print("Dry-run complete. Review the CSV, then re-run with --apply or --apply-csv.")
        return 0

    success, skipped = execute_renames(
        proposals,
        args.rename_log,
        copy_mode=args.copy,
        output_dir=args.output_dir,
    )
    verb = "Copied" if args.copy else "Renamed"
    print(f"{verb}: {success} | Skipped: {skipped}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
