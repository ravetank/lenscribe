"""Find the photos, caption each one and propose its name."""

from __future__ import annotations

import argparse
import logging
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from queue import Empty, Full, Queue
from threading import Event, Thread
from typing import Any

from PIL import ExifTags, Image, ImageOps
from tqdm import tqdm

from . import shutdown
from .captions import Captions, fingerprint
from .engine import (
    PROMPT,
    free_gpu_memory,
    generate_caption_from_inputs,
    prepare_caption_inputs,
    runs_on_gpu,
)
from .names import NameBook, build_stem, validate_caption
from .proposals import Proposal

log = logging.getLogger(__name__)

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


@dataclass
class PreparedItem:
    """CPU-side prepared sample for the GPU inference stage."""

    path: Path
    photo: str  # the fingerprint of its contents
    width: int
    height: int
    size_bytes: int
    model_inputs: dict[str, Any] | None = None
    error: str | None = None


def iter_images(root: Path, recursive: bool) -> Iterable[Path]:
    pattern = "**/*" if recursive else "*"
    for path in sorted(root.glob(pattern)):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            yield path


def upright_size(img: Image.Image) -> tuple[int, int]:
    """The size a photo has once its EXIF rotation is applied, without reading its pixels."""
    turned = img.getexif().get(ExifTags.Base.Orientation) in (5, 6, 7, 8)
    return (img.height, img.width) if turned else img.size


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
    captions: Captions,
    work_queue: Queue[PreparedItem | object],
    stop_event: Event,
    pin_memory: bool,
) -> None:
    for path in paths:
        if stop_event.is_set():
            break

        photo = ""
        try:
            photo = fingerprint(path)
            finished = captions.get(photo) is not None
            with Image.open(path) as img:
                size_bytes = path.stat().st_size
                if not finished:
                    img = ImageOps.exif_transpose(img).convert("RGB")
                    width, height = img.size
                else:
                    width, height = upright_size(img)

                if finished:
                    item = PreparedItem(
                        path=path,
                        photo=photo,
                        width=width,
                        height=height,
                        size_bytes=size_bytes,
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
                        photo=photo,
                        width=width,
                        height=height,
                        size_bytes=size_bytes,
                        model_inputs=model_inputs,
                    )
        except Exception as exc:
            item = PreparedItem(
                path=path,
                photo=photo,
                width=0,
                height=0,
                size_bytes=0,
                error=f"{type(exc).__name__}: {exc}",
            )

        if not _offer_queue_item(work_queue, item, stop_event):
            return

    _offer_queue_item(work_queue, _PREFETCH_SENTINEL, stop_event)


def collect_proposals(args: argparse.Namespace, model, processor, device: str) -> list[Proposal]:
    settings = {
        "engine": "transformers",
        "model": args.model,
        "quant": args.quant,
        "prompt": args.prompt or PROMPT,
        "max_pixels": args.max_pixels,
        "max_new_tokens": args.max_new_tokens,
    }
    with Captions(args.checkpoint, settings) as captions:
        return caption_photos(args, model, processor, device, captions)


def caption_photos(
    args: argparse.Namespace, model, processor, device: str, captions: Captions
) -> list[Proposal]:
    paths = list(iter_images(args.input, args.recursive))
    if args.limit > 0:
        paths = paths[: args.limit]

    if not paths:
        log.warning("No images found in %s", args.input)
        return []

    log.info("Found %d images to process", len(paths))

    prompt = args.prompt or PROMPT
    names = NameBook(args.input, for_copies=args.copy)
    proposals: list[Proposal] = []
    new_captions = 0
    cached_captions = 0

    prefetch = max(1, args.prefetch)
    pin_memory = runs_on_gpu(device)
    work_queue: Queue[PreparedItem | object] = Queue(maxsize=prefetch)
    stop_event = Event()
    producer = Thread(
        target=_preprocess_worker,
        args=(paths, processor, prompt, captions, work_queue, stop_event, pin_memory),
        daemon=True,
    )
    producer.start()

    progress = tqdm(total=len(paths), desc="Captioning", unit="img", disable=args.verbose >= 2)

    try:
        while True:
            if shutdown.requested:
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

                # Looked up again, because an identical photo may just have been captioned.
                raw_caption = captions.get(work_item.photo)
                if raw_caption is not None:
                    cached_captions += 1
                    log.debug("Finished before: %s", path.name)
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
                    captions.save(work_item.photo, raw_caption)
                    new_captions += 1

                    # VRAM hygiene
                    free_gpu_memory()

                caption = validate_caption(raw_caption)
                stem = build_stem(
                    caption,
                    work_item.width,
                    work_item.height,
                    work_item.size_bytes,
                    args.include_filesize,
                    args.max_slug_length,
                )
                new_name, status = names.choose(path, stem)

                proposals.append(
                    Proposal(
                        source=str(path.absolute()),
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
                        source=str(path.absolute()),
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

            if shutdown.requested:
                log.warning("Shutdown: stopping after %d/%d images", len(proposals), len(paths))
                break
    finally:
        progress.close()
        stop_event.set()
        producer.join(timeout=2.0)

    log.info(
        "Captioning complete — %d new, %d cached, %d total",
        new_captions,
        cached_captions,
        len(proposals),
    )
    return proposals
