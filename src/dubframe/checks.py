"""Check an edited CSV from start to end, before any photo changes."""

from __future__ import annotations

import ctypes
import os
import re
from dataclasses import dataclass, replace
from pathlib import Path

from .proposals import CsvRow, Proposal, read_csv

STATUSES = ("ready", "same-name", "error", "skipped")

# What Windows refuses in a file name. Refused on Linux too, so that photos can move between them.
FORBIDDEN_CHARACTERS = re.compile(r'[<>:"|?*\x00-\x1f]')
DEVICE_NAMES = re.compile(r"(con|prn|aux|nul|conin\$|conout\$|(com|lpt)[0-9¹²³])", re.IGNORECASE)
LONGEST_NAME = 255
LONGEST_OLD_WINDOWS_PATH = 259


@dataclass
class CheckedCsv:
    """The changes a CSV asks for, in an order that works, and the rows that can't be done."""

    ready: list[Proposal]
    problems: list[tuple[int, str]]  # the row as a spreadsheet numbers it, and what is wrong

    @property
    def bad_rows(self) -> int:
        return len({number for number, _ in self.problems})


@dataclass
class Wish:
    """One row that asks for a photo to get another name."""

    row: int
    source: Path
    target: Path


def check_csv(path: Path, output_dir: Path | None = None) -> CheckedCsv:
    """Read and check a CSV. With an output folder, check it for copying instead of renaming."""
    problems: list[tuple[int, str]] = []
    wishes: list[Wish] = []
    row_of_photo: dict[str, int] = {}
    row_of_target: dict[str, int] = {}
    stuck: dict[str, int] = {}  # photos that keep their name because their row has a problem

    for row in read_csv(path):
        if output_dir and row.status == "same-name":
            # The name is right, so there is nothing to rename, but a copy is still wanted.
            row = replace(row, status="ready")
        found = row_problems(row)
        if not found and row.status == "ready":
            source = Path(row.source).absolute()
            target = (output_dir.absolute() if output_dir else source.parent) / row.name
            photo, name = place(source), place(target).lower()
            if photo in row_of_photo and not output_dir:
                found = [f"the same photo is in row {row_of_photo[photo]} already"]
            elif name in row_of_target:
                found = [f"row {row_of_target[name]} has the name {row.name} already"]
            elif path_is_too_long(target):
                found = [f"{target} is longer than this Windows allows for a path"]
            else:
                row_of_photo[photo] = row_of_target[name] = row.number
                if str(target) != str(source):
                    wishes.append(Wish(row.number, source, target))
        if found:
            stuck[place(Path(row.source))] = row.number
        problems += [(row.number, problem) for problem in found]

    if output_dir:
        in_order = [wish for wish in wishes if not os.path.lexists(wish.target)]
        problems += [(wish.row, taken(wish)) for wish in wishes if os.path.lexists(wish.target)]
    else:
        in_order, clashes = put_in_order(wishes, stuck)
        problems += clashes

    ready = [Proposal(str(w.source), "", "", 0, 0, 0, w.target.name, "ready") for w in in_order]
    return CheckedCsv(ready, sorted(problems))


def row_problems(row: CsvRow) -> list[str]:
    """What is wrong with a row by itself."""
    if row.extra_cells:
        return ["it has more cells than there are columns. A name with a comma needs quotes"]
    if row.status not in STATUSES:
        said = f'the status "{row.status}" isn\'t known' if row.status else "the status is blank"
        return [f"{said}. Use ready to rename the photo, or skipped to leave it alone"]
    if row.status != "ready":
        return []

    if not row.source.strip():
        return ["source_path is blank"]
    found = []
    if not Path(row.source).is_file():
        missing = f"there is no photo at {row.source}"
        if not Path(row.source).is_absolute():
            missing += f", looking from {Path.cwd()}"
        found.append(missing)
    if row.name == Path(row.source).name:
        return found  # nothing to rename, so its name is fine as it is
    if problem := name_problem(row.name, Path(row.source).suffix):
        found.append(problem)
    return found


def name_problem(name: str, extension: str) -> str:
    """Why a photo can't get this name, or an empty string."""
    if not name:
        return "the new name is blank"
    if not is_plain_name(name):
        return f"{name} holds a folder. Only the name itself can change"
    if forbidden := FORBIDDEN_CHARACTERS.search(name):
        return f"{name!r} holds {forbidden.group()!r}, which Windows doesn't allow in a name"
    if name.endswith("."):
        return f"{name} ends in a dot, which Windows doesn't allow"
    if DEVICE_NAMES.fullmatch(name.split(".")[0].rstrip()):
        return f"{name} is a name that Windows keeps for itself"
    units = len(name.encode("utf-16-le", "surrogatepass")) // 2
    if units > LONGEST_NAME or (os.name != "nt" and len(os.fsencode(name)) > LONGEST_NAME):
        return f"the new name is too long ({len(name)} characters)"
    if Path(name).suffix.lower() != extension.lower():
        return f"{name} must keep the extension {extension or '(none)'}"
    return ""


def is_plain_name(name: str) -> bool:
    """Whether this is only a file name, with no folder in it on any system."""
    return name not in ("", ".", "..") and not re.search(r"[/\\]|^[A-Za-z]:", name)


def path_is_too_long(path: Path) -> bool:
    if os.name != "nt" or len(str(path)) <= LONGEST_OLD_WINDOWS_PATH:
        return False
    return not long_paths_allowed()


def long_paths_allowed() -> bool:
    """Whether this Windows has its limit of 260 characters switched off."""
    allowed = ctypes.WinDLL("ntdll").RtlAreLongPathsEnabled
    allowed.restype = ctypes.c_ubyte
    return bool(allowed())


def place(path: Path) -> str:
    """One spelling for every way to write the same path on this system."""
    return os.path.normcase(os.path.abspath(path))


def is_inside(path: Path, folder: Path) -> bool:
    return Path(place(folder)) in Path(place(path)).parents


def differs_only_in_case(first: Path, second: Path) -> bool:
    """Whether two names mean one file on this system, as a.JPG and a.jpg do on Windows."""
    return str(first) != str(second) and place(first) == place(second)


def taken(wish: Wish) -> str:
    return f"{wish.target.name} already exists in {wish.target.parent}"


def put_in_order(
    wishes: list[Wish], stuck: dict[str, int]
) -> tuple[list[Wish], list[tuple[int, str]]]:
    """Order the renames so that a name is free before the next photo needs it.

    Returns the renames that work, and what is wrong with the others. ``stuck`` says which photos
    can't move and why: it holds the row that names each of them.
    """
    stuck = dict(stuck)
    renamed_away = {place(wish.source): wish for wish in wishes}
    works: dict[int, bool] = {}
    in_order: list[Wish] = []
    problems: list[tuple[int, str]] = []

    def is_free(wish: Wish) -> bool:
        return not os.path.lexists(wish.target) or differs_only_in_case(wish.source, wish.target)

    for first in wishes:
        # Follow the names from photo to photo, until one is free or can't become free.
        chain: dict[int, Wish] = {}
        wish: Wish | None = first
        while wish and wish.row not in works and wish.row not in chain:
            chain[wish.row] = wish
            wish = None if is_free(wish) else renamed_away.get(place(wish.target))
        if wish and wish.row in chain:
            circle = sorted(list(chain)[list(chain).index(wish.row) :])
            rows = ", ".join(map(str, circle[:5]))
            if len(circle) > 5:
                rows += f" and {len(circle) - 5} more"
            for row in circle:
                works[row] = False
                stuck[place(chain[row].source)] = row
                problems.append((row, f"rows {rows} trade names. Give one a new name first"))
        for wish in reversed(chain.values()):
            if wish.row in works:
                continue
            holder = renamed_away.get(place(wish.target))
            works[wish.row] = is_free(wish) or bool(holder and works[holder.row])
            if works[wish.row]:
                in_order.append(wish)
                continue
            stuck[place(wish.source)] = wish.row
            if row := stuck.get(place(wish.target)):
                said = f"{wish.target.name} isn't free, because row {row} has a problem"
            else:
                said = taken(wish)
            problems.append((wish.row, said))
    return in_order, problems
