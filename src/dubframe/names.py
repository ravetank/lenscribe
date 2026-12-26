"""Turn a raw caption into a safe file name."""

from __future__ import annotations

import logging
import re
from pathlib import Path

from slugify import slugify

log = logging.getLogger(__name__)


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


def has_right_name(path: Path, stem: str) -> bool:
    """Whether a photo is already called what it should be, with or without a number after it.

    Capitals don't count, because Windows sees no difference and someone may have chosen them.
    """
    number = r"(__([2-9]|[1-9][0-9]+))?"
    wanted = re.escape(stem.lower()) + number + re.escape(path.suffix.lower())
    return re.fullmatch(wanted, path.name.lower()) is not None


class NameBook:
    """Hands out names, so that no two photos get the same one."""

    def __init__(self, folder: Path, *, for_copies: bool = False):
        self.for_copies = for_copies
        self.taken = {p.name.lower() for p in folder.iterdir() if p.is_file()}
        self.given: set[str] = set()

    def choose(self, path: Path, stem: str) -> tuple[str, str]:
        """The name for a photo, and its status."""
        if not has_right_name(path, stem):
            return self.make_unique(path, stem), "ready"
        if not self.for_copies:
            return path.name, "same-name"
        # A copy is wanted of every photo, so this one is copied under the name it has. Photos
        # from two subfolders can share a name, and only the first can keep it in one folder.
        if path.name.lower() in self.given:
            return self.make_unique(path, stem), "ready"
        self.given.add(path.name.lower())
        return path.name, "ready"

    def make_unique(self, path: Path, stem: str) -> str:
        suffix = path.suffix.lower()
        name = f"{stem}{suffix}"
        number = 2
        while (
            name.lower() in self.taken
            or name.lower() in self.given
            or path.with_name(name).exists()
        ):
            name = f"{stem}__{number}{suffix}"
            number += 1
        self.given.add(name.lower())
        return name
