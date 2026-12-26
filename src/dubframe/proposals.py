"""A proposed name for one photo, and the CSV it is reviewed in."""

from __future__ import annotations

import csv
import logging
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)

CSV_FIELDS = [
    "source_path",
    "caption",
    "width",
    "height",
    "size_bytes",
    "proposed_name",
    "status",
]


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
