"""A proposed name for one photo, and the CSV it is reviewed in."""

from __future__ import annotations

import csv
import io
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
NEEDED_FIELDS = ("source_path", "proposed_name", "status")

# The mark at the start tells Excel the file is UTF-8. Without it, Excel spoils accented letters.
CSV_ENCODING = "utf-8-sig"


class CsvError(Exception):
    """The CSV as a whole can't be used."""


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
class CsvRow:
    number: int  # as a spreadsheet shows it, so the headings are row 1
    source: str
    name: str
    status: str
    extra_cells: bool


def write_csv(path: Path, proposals: list[Proposal]) -> Path | None:
    """Write the preview. An earlier CSV that differs is kept, because it may hold edits.

    Returns where the earlier CSV is now, or None when there was nothing to keep.
    """
    text = io.StringIO(newline="")
    writer = csv.writer(text)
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
    return replace_file(path, text.getvalue().encode(CSV_ENCODING))


def replace_file(path: Path, contents: bytes, *, keep: bool = True) -> Path | None:
    """Write a file in one step, and keep a different one that was there."""
    path.parent.mkdir(parents=True, exist_ok=True)
    kept = None
    if path.exists():
        if path.read_bytes() == contents:
            return None
        kept = free_name_beside(path) if keep else None
    # Written in full first, so that a full disk can't cost the earlier file its place.
    unfinished = path.with_name(f".{path.name}.dubframe-part")
    try:
        unfinished.write_bytes(contents)
        if kept:
            path.rename(kept)
        unfinished.replace(path)
    finally:
        unfinished.unlink(missing_ok=True)
    log.info("Wrote CSV: %s", path)
    return kept


def free_name_beside(path: Path) -> Path:
    number = 1
    while (candidate := path.with_name(f"{path.stem}.old-{number}{path.suffix}")).exists():
        number += 1
    return candidate


def read_csv(path: Path) -> list[CsvRow]:
    """Read every row of a proposals CSV that isn't empty."""
    try:
        with path.open("r", newline="", encoding=CSV_ENCODING) as f:
            rows = list(csv.reader(f))
    except UnicodeDecodeError as exc:
        raise CsvError(
            f"{path} isn't saved as UTF-8. In Excel, save it as the type 'CSV UTF-8'"
        ) from exc
    except (OSError, csv.Error) as exc:
        raise CsvError(f"{path} can't be read: {exc}") from exc

    if not rows:
        raise CsvError(f"{path} is empty")
    headings = [cell.strip() for cell in rows[0]]
    missing = [name for name in NEEDED_FIELDS if name not in headings]
    if missing:
        raise CsvError(
            f"{path} has no column named {', '.join(missing)}. "
            "The first row must hold the column names, with commas between them"
        )
    repeated = [name for name in NEEDED_FIELDS if headings.count(name) > 1]
    if repeated:
        raise CsvError(f"{path} has more than one column named {', '.join(repeated)}")

    source, name, status = (headings.index(field) for field in NEEDED_FIELDS)

    def cell(row: list[str], column: int) -> str:
        return row[column] if column < len(row) else ""

    return [
        CsvRow(
            number,
            cell(row, source),
            cell(row, name).strip(),
            cell(row, status).strip().lower(),
            any(extra.strip() for extra in row[len(headings) :]),
        )
        for number, row in enumerate(rows[1:], start=2)
        if any(value.strip() for value in row)
    ]
