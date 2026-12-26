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
