"""Find the photos, caption each one and propose its name."""

from __future__ import annotations

import logging
from collections import deque
from collections.abc import Iterable, Iterator
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Any

from PIL import ExifTags, Image, ImageOps
from tqdm import tqdm

from . import shutdown
from .captions import Captions, fingerprint
from .checks import is_inside
from .engine import Engine, EngineError, PhotoError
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


def iter_images(root: Path, recursive: bool) -> Iterable[Path]:
    pattern = "**/*" if recursive else "*"
    for path in sorted(root.glob(pattern)):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            yield path


def upright_size(img: Image.Image) -> tuple[int, int]:
    """The size a photo has once its EXIF rotation is applied, without reading its pixels."""
    turned = img.getexif().get(ExifTags.Base.Orientation) in (5, 6, 7, 8)
    return (img.height, img.width) if turned else img.size


@dataclass
class Outcome:
    """What came of one photo."""

    path: Path
    width: int = 0
    height: int = 0
    size_bytes: int = 0
    raw_caption: str = ""
    reused: bool = False
    error: str = ""


@dataclass
class PreparedPhoto:
    fingerprint: str
    width: int
    height: int
    size_bytes: int
    ready_for_model: Any  # None when its caption was finished before


class Captioner:
    """Captions photos with an engine, several at a time, and keeps each caption at once."""

    def __init__(self, engine: Engine, captions: Captions, look_ahead: int):
        self.engine = engine
        self.captions = captions
        self.window = engine.at_once + max(1, look_ahead)
        self.preparing = ThreadPoolExecutor(engine.at_once, thread_name_prefix="prepare")
        self.asking = ThreadPoolExecutor(engine.at_once, thread_name_prefix="caption")
        self.stopping = False
        self.engine_failed = False
        self._lock = Lock()
        self._photo_locks: dict[str, Lock] = {}

    def run(self, paths: Iterable[Path]) -> Iterator[Outcome]:
        """Give the outcomes in the order of the photos. Ends early after Ctrl+C."""
        waiting: deque[Future[Outcome | None]] = deque()
        current: list[Future[Outcome | None]] = []
        remaining = iter(paths)
        try:
            while True:
                while len(waiting) < self.window and (path := next(remaining, None)):
                    prepared = self.preparing.submit(self._prepare, path)
                    waiting.append(self.asking.submit(self._caption, path, prepared))
                if not waiting:
                    return
                current = [waiting.popleft()]
                outcome = self._wait_for(current[0])
                if outcome:
                    yield outcome
                if shutdown.requested:
                    # Some of the photos under way may have finished, in any order.
                    for future in waiting:
                        if outcome := self._wait_for(future):
                            yield outcome
                    return
        finally:
            self._stop()
            # Nothing may still be saving a caption when the caller closes the file.
            for future in [*current, *waiting]:
                while not future.done():
                    wait([future], timeout=0.1)

    def _wait_for(self, future: Future[Outcome | None]) -> Outcome | None:
        # Short waits, because Windows only lets Ctrl+C through between them. wait() alone never
        # ends for a photo that was cancelled before it began, so done() decides.
        while not future.done():
            wait([future], timeout=0.1)
            if shutdown.requested:
                self._stop()
        try:
            return future.result()
        except CancelledError:
            return None

    def _stop(self) -> None:
        if not self.stopping:
            self.stopping = True
            self.engine.stop()
            self.preparing.shutdown(wait=False, cancel_futures=True)
            self.asking.shutdown(wait=False, cancel_futures=True)

    def _prepare(self, path: Path) -> PreparedPhoto:
        photo = fingerprint(path)
        with Image.open(path) as image:
            size_bytes = path.stat().st_size
            if self.captions.get(photo) is not None:
                return PreparedPhoto(photo, *upright_size(image), size_bytes, None)
            upright = ImageOps.exif_transpose(image).convert("RGB")
            return PreparedPhoto(photo, *upright.size, size_bytes, self.engine.prepare(upright))

    def _caption(self, path: Path, preparation: Future[PreparedPhoto]) -> Outcome | None:
        """The outcome for one photo, or None when the run stopped before it."""
        try:
            prepared = preparation.result()
            # Two identical photos wait for each other here, so the second reuses the caption.
            with self._lock_for(prepared.fingerprint):
                caption = self.captions.get(prepared.fingerprint)
                reused = caption is not None
                if caption is None:
                    if self.stopping or self.engine_failed or shutdown.requested:
                        return None
                    caption = self.engine.caption(prepared.ready_for_model)
                    self.captions.save(prepared.fingerprint, caption)
            return Outcome(
                path,
                prepared.width,
                prepared.height,
                prepared.size_bytes,
                caption,
                reused,
            )
        except EngineError:
            self.engine_failed = True  # so that no other photo is tried meanwhile
            raise
        except CancelledError:
            raise
        except Exception as exc:
            if self.stopping or shutdown.requested:
                return None
            kind = "" if isinstance(exc, PhotoError) else f"{type(exc).__name__}: "
            return Outcome(path, error=f"{kind}{exc}")

    def _lock_for(self, photo: str) -> Lock:
        with self._lock:
            return self._photo_locks.setdefault(photo, Lock())


def find_photos(folder: Path, recursive: bool, limit: int, skip: Path | None = None) -> list[Path]:
    """The photos to caption, without those in ``skip``, a folder of copies inside ``folder``."""
    paths = list(iter_images(folder, recursive))
    if skip and is_inside(skip, folder):
        paths = [path for path in paths if not is_inside(path, skip)]
    return paths[:limit] if limit > 0 else paths


def propose_names(
    paths: list[Path],
    engine: Engine,
    captions: Captions,
    names: NameBook,
    *,
    look_ahead: int,
    include_filesize: bool,
    max_slug_length: int,
    show_progress: bool,
) -> list[Proposal]:
    """Caption the photos and propose a name for each."""
    log.info("Found %d images to process", len(paths))
    proposals: list[Proposal] = []
    reused = 0
    outcomes = Captioner(engine, captions, look_ahead).run(paths)
    for photo in tqdm(
        outcomes, total=len(paths), desc="Captioning", unit="img", disable=not show_progress
    ):
        source = str(photo.path.absolute())
        if photo.error:
            log.error("Failed on %s: %s", photo.path, photo.error)
            caption = f"ERROR: {photo.error}"
            proposals.append(Proposal(source, caption, "", 0, 0, 0, photo.path.name, "error"))
            continue
        reused += photo.reused
        caption = validate_caption(photo.raw_caption)
        stem = build_stem(
            caption,
            photo.width,
            photo.height,
            photo.size_bytes,
            include_filesize,
            max_slug_length,
        )
        new_name, status = names.choose(photo.path, stem)
        proposals.append(
            Proposal(
                source=source,
                caption=caption,
                stem=stem,
                width=photo.width,
                height=photo.height,
                size_bytes=photo.size_bytes,
                new_name=new_name,
                status=status,
            )
        )
    log.info("Captioned %d photos, %d of them before this run", len(proposals), reused)
    return proposals
