"""Shared helpers for the safety tests."""

import csv
import hashlib

import pytest
from PIL import Image
from transformers import COLOURS  # the stand-in in tests/stubs


def known_fault(step, what, raises=AssertionError):
    """Mark a fault found in the December 2026 audit that a later step fixes.

    The test states the right behaviour, so today it is expected to fail. ``strict`` turns an
    unexpected pass into a failure, so whoever fixes the fault has to remove the mark.
    ``raises`` pins how it fails, so a new and different fault isn't hidden behind the mark.
    """
    return pytest.mark.xfail(strict=True, raises=raises, reason=f"plan step {step}: {what}")


def make_image(path, colour="red", size=(64, 48), **save_options):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, COLOURS[colour]).save(path, **save_options)
    return path


def snapshot(folder):
    """Every file below ``folder`` with the SHA-256 of its contents."""
    return {
        path.relative_to(folder).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in folder.rglob("*")
        if path.is_file()
    }


def read_rows(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def write_rows(path, rows, *, fields=None, encoding="utf-8"):
    with path.open("w", newline="", encoding=encoding) as handle:
        writer = csv.DictWriter(handle, fields or list(rows[0]), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def apply_rows(run, work, rows, *flags, **options):
    """Save an edited CSV and apply it. Returns the exit code."""
    write_rows(work / "edited.csv", rows, **options)
    return run("--apply-csv", work / "edited.csv", *flags)
