"""Compare vision models on your own photos, as was done for Dubframe's default.

docs/model-test.md says how. Everything stays on this computer. The photos are only read.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import unicodedata
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path

from PIL import Image, ImageOps
from slugify import slugify

from dubframe import cli, shutdown
from dubframe.captions import Captions, fingerprint
from dubframe.checks import is_inside
from dubframe.engine import EngineError, PhotoError
from dubframe.folders import data_folder
from dubframe.names import validate_caption
from dubframe.pipeline import Captioner, find_photos
from dubframe.server_engine import Stopped

WANTED_PHOTOS = 100
NARROW = 3  # so few names more or less say nothing about which model is better
SLUG_LENGTH = 90  # as Dubframe's own default
NO_NAME = "unlabeled-image"  # what Dubframe falls back on


@dataclass(frozen=True)
class Entrant:
    label: str
    model: str  # must be part of the name the model goes by, so the wrong one can't be measured
    role: str  # "today", "challenger" or "small"
    options: tuple[str, ...] = ("--engine", "server")


TODAY = "today"
ENTRANTS = {
    # Exactly how the old scripts did it.
    TODAY: Entrant(
        "Today's setup, Qwen3-VL-8B 4-bit in PyTorch",
        "Qwen3-VL-8B",
        "today",
        ("--engine", "transformers", "--quant", "4bit", "--max-new-tokens", "32"),
    ),
    "qwen3-vl-8b-q4": Entrant("Qwen3-VL-8B 4-bit", "Qwen3-VL-8B", "challenger"),
    "qwen3.5-9b-q8": Entrant("Qwen3.5-9B 8-bit", "Qwen3.5-9B", "challenger"),
    "qwen3.5-9b-q4": Entrant("Qwen3.5-9B 4-bit", "Qwen3.5-9B", "challenger"),
    "qwen3.5-4b-q4": Entrant("Qwen3.5-4B 4-bit", "Qwen3.5-4B", "challenger"),
    "qwen3.8-27b-q4": Entrant("Qwen3.8-27B 4-bit", "Qwen3.8-27B", "challenger"),
    "small-gpu": Entrant("Qwen3.5-4B 4-bit on the 8 GB card", "Qwen3.5-4B", "small"),
    "cpu": Entrant("Qwen3.5-2B 4-bit without a graphics card", "Qwen3.5-2B", "small"),
}


class TestError(Exception):
    """The test can't go on. The message says why."""

    __test__ = False  # not a test case, whatever pytest makes of the name


# ── The rules a name has to follow ───────────────────────────────────────────

BANNED_WORDS = ("image", "photo", "picture", "screenshot", "showing", "featuring")


def broken_rules(caption: str) -> list[str]:
    """Which rules of the prompt the model's own words break, before Dubframe tidies them."""
    broken = []
    text = caption.strip()
    words = text.split()
    if not 4 <= len(words) <= 10:
        broken.append(f"{len(words)} words, not 4 to 10")
    if text != text.lower():
        broken.append("capitals")
    if found := [word for word in BANNED_WORDS if re.search(rf"\b{word}s?\b", text.lower())]:
        broken.append(f"says {', '.join(found)}")
    if re.search(r"\d+\s*[x×]\s*\d+", text.lower()):
        broken.append("dimensions")
    if re.search(r"\b(19|20)\d\d[-/.]\d{1,2}([-/.]\d{1,2})?\b", text):
        broken.append("a date")
    if re.search(r"\.(jpe?g|png|webp|gif|bmp|tiff?|jfif)\b", text.lower()):
        broken.append("a file extension")
    elif re.search(r"[.!?;:](\s|$)", text):
        broken.append("sentence punctuation")
    if re.search(r"[\"“”‘`]|(^|\s)'|'(\s|$)", text):
        broken.append("quotes")
    if any(unicodedata.category(letter) == "So" for letter in text):
        broken.append("an emoji")
    return broken


def name_from(caption: str) -> str:
    """The words that would be in the file name, without the size that Dubframe adds.

    Nothing when Dubframe would have to fall back on "unlabeled-image".
    """
    tidied = validate_caption(caption)
    if tidied == NO_NAME:
        return ""
    return slugify(tidied, separator="-", max_length=SLUG_LENGTH)


# ── Files with results ───────────────────────────────────────────────────────


def read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except ValueError as exc:
        raise TestError(f"{path} is damaged ({exc}). Move it away and try again") from exc


def write_json(path: Path, content) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    draft = path.with_name(path.name + ".part")
    draft.write_text(json.dumps(content, ensure_ascii=False, indent=2), encoding="utf-8")
    draft.replace(path)


def check_photos(folder: Path, results: Path) -> dict[str, Path]:
    """The photos by number, sure to be the same ones, with the same contents, as last time."""
    if not folder.is_dir():
        raise TestError(f"There is no folder {folder}")
    if is_inside(results, folder) or results.resolve() == folder.resolve():
        raise TestError("The results can't go in the folder with the photos, where nothing changes")
    paths = find_photos(folder, recursive=True, limit=0)
    if not paths:
        raise TestError(f"There are no photos in {folder}")
    found = {path.relative_to(folder).as_posix(): fingerprint(path) for path in paths}
    listed = read_json(results / "photos.json")
    if listed is None:
        listed = {"folder": str(folder.resolve()), "photos": found}
        write_json(results / "photos.json", listed)
    elif listed["photos"] != found:
        changed = sorted(set(listed["photos"].items()) ^ set(found.items()))
        raise TestError(
            f"The photos aren't the ones this test began with, for example {changed[0][0]}. Every "
            "model has to see the same photos. Put them back, or start over with another --results"
        )
    if len(paths) != WANTED_PHOTOS:
        print(f"Note: there are {len(paths)} photos, and the plan asks for {WANTED_PHOTOS}.")
    return {f"{number:03}": folder / name for number, name in enumerate(found, start=1)}


# ── Measuring one model ──────────────────────────────────────────────────────


class GpuWatch:
    """Notes the memory each NVIDIA card has in use, by asking nvidia-smi twice a second.

    It is the memory of the whole card, because Windows doesn't say how much one program uses. So
    close other programs that use the card, and look at how much was in use before.
    """

    def __init__(self):
        self.program = shutil.which("nvidia-smi")
        self.cards: dict[str, dict] = {}
        self._ended = threading.Event()
        self._look()
        self._thread = threading.Thread(target=self._watch, daemon=True)
        self._thread.start()

    def _watch(self) -> None:
        while self.program and not self._ended.wait(0.5):
            self._look()

    def _look(self) -> None:
        if not self.program:
            return
        command = [
            self.program,
            "--query-gpu=index,name,memory.used,memory.total",
            "--format=csv,noheader,nounits",
        ]
        try:
            said = subprocess.run(command, capture_output=True, text=True, timeout=10, check=True)
        except (OSError, subprocess.SubprocessError):
            return
        for line in said.stdout.splitlines():
            try:
                index, name, used, total = (part.strip() for part in line.split(","))
                used, total = int(used), int(total)
            except ValueError:
                continue
            card = self.cards.setdefault(
                index, {"name": name, "total_mb": total, "before_mb": used, "peak_mb": used}
            )
            card["peak_mb"] = max(card["peak_mb"], used)

    def stop(self) -> list[dict]:
        self._ended.set()
        self._thread.join(15)
        self._look()
        return list(self.cards.values())


def plain(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def run_entrant(args: argparse.Namespace, engine_options: list[str]) -> None:
    entrant = ENTRANTS[args.entrant]
    done = args.results / f"run-{args.entrant}.json"
    if done.exists() and not args.again:
        raise TestError(f"{args.entrant} was measured before. Add --again to replace {done}")
    if args.again and (args.results / "judging.json").exists():
        raise TestError(
            "Names of this test were judged already, so a model can't be measured again. Start "
            "over with another --results"
        )
    photos = check_photos(args.photos, args.results)
    if args.limit:
        if entrant.role != "small":
            raise TestError("--limit is only for the small check, because the others are compared")
        photos = dict(list(photos.items())[: args.limit])

    # The same options and defaults as a real run. What makes this entrant what it is comes last.
    options = cli.parse_args(["--probe", *engine_options, *entrant.options])

    def is_right_model(engine) -> None:
        model = str(engine.settings["model"])
        if plain(entrant.model) not in plain(model):
            raise TestError(
                f"{args.entrant} is about {entrant.model}, but the model that answers is {model}"
            )
        print(f"Measuring {entrant.label}: {model}, {engine.at_once} photos at a time")

    measured = measure(options, photos, args.results, args.entrant, is_right_model)
    check_photos(args.photos, args.results)  # proves that the photos are as they were
    write_json(done, {"entrant": args.entrant, **measured})
    print(describe(args.entrant, load_run(args.results, args.entrant)))


def measure(
    options: argparse.Namespace,
    photos: dict[str, Path],
    results: Path,
    name: str,
    check: Callable[[object], None],
    warm_up: int = 0,
) -> dict:
    """Name every photo once and time it. ``check`` sees the engine first, and may refuse it.

    ``warm_up`` is how many photos are named beforehand without counting, so that work an engine
    only does the first time isn't timed.
    """
    watch = GpuWatch()  # before the model is loaded
    began = time.monotonic()
    try:
        engine = cli.open_engine(options)
    except EngineError as exc:
        watch.stop()
        raise TestError(str(exc)) from exc
    loading = time.monotonic() - began
    captions_file = results / f"captions-{name}.db.part"
    captions_file.unlink(missing_ok=True)
    try:
        check(engine)
        if warm_up:
            with ThreadPoolExecutor(engine.at_once) as pool:
                list(pool.map(partial(name_uncounted, engine), list(photos.values())[:warm_up]))
        rows = {}
        # An empty file for each run, so that no caption from before counts as fast.
        with Captions(captions_file, engine.settings) as captions:
            numbers = {path: number for number, path in photos.items()}
            began = time.monotonic()
            for outcome in Captioner(engine, captions, options.prefetch).run(photos.values()):
                broken = [] if outcome.error else broken_rules(outcome.raw_caption)
                rows[numbers[outcome.path]] = {
                    "said": outcome.raw_caption,
                    "name": "" if outcome.error else name_from(outcome.raw_caption),
                    "broken_rules": broken,
                    "error": outcome.error,
                }
                print(f"  {len(rows)} of {len(photos)}", end="\r", flush=True)
            seconds = time.monotonic() - began
    except EngineError as exc:
        raise TestError(f"{exc}. Nothing was saved for {name}") from exc
    finally:
        engine.close()
        cards = watch.stop()
        for leftover in results.glob(captions_file.name + "*"):
            leftover.unlink(missing_ok=True)
    if shutdown.requested or len(rows) != len(photos):
        raise TestError(f"Stopped early. Nothing was saved for {name}")
    return {
        "settings": engine.settings,
        "photos_at_once": engine.at_once,
        "loading_seconds": round(loading, 1),
        "seconds_per_photo": round(seconds / len(rows), 3),
        "gpu_memory": cards,
        "photos": dict(sorted(rows.items())),
    }


def name_uncounted(engine, path: Path) -> None:
    if shutdown.requested:
        return
    try:
        with Image.open(path) as image:
            engine.caption(engine.prepare(ImageOps.exif_transpose(image).convert("RGB")))
    except (PhotoError, Stopped):
        pass  # the run itself tries it again and counts it, or sees that it has to stop


# ── What the script can measure ──────────────────────────────────────────────


@dataclass
class Run:
    key: str
    data: dict

    @property
    def photos(self) -> dict[str, dict]:
        return self.data["photos"]

    @property
    def seconds(self) -> float:
        return self.data["seconds_per_photo"]

    @property
    def errors(self) -> int:
        return sum(not row["name"] for row in self.photos.values())

    @property
    def broken(self) -> int:
        return sum(bool(row["name"] and row["broken_rules"]) for row in self.photos.values())

    @property
    def repeated(self) -> int:
        """How many photos got a name that an earlier photo had."""
        counts = Counter(row["name"] for row in self.photos.values() if row["name"])
        return sum(count - 1 for count in counts.values())

    @property
    def trouble(self) -> int:
        return self.errors + self.broken + self.repeated


def load_run(results: Path, key: str) -> Run | None:
    data = read_json(results / f"run-{key}.json")
    return data and Run(key, data)


def memory(run: Run) -> str:
    cards = [
        f"{card['name'].removeprefix('NVIDIA ').removeprefix('GeForce ')} "
        f"{card['peak_mb'] / 1024:.1f} of {card['total_mb'] / 1024:.0f} GB "
        f"({card['before_mb'] / 1024:.1f} before)"
        for card in run.data["gpu_memory"]
    ]
    return ", ".join(cards) or "not measured"


def describe(key: str, run: Run) -> str:
    return (
        f"{ENTRANTS[key].label}: {run.seconds:.2f} s per photo, {run.errors} without a name, "
        f"{run.broken} broke a rule, {run.repeated} repeated. Peak memory: {memory(run)}"
    )


def all_runs(results: Path) -> dict[str, Run]:
    return {key: run for key in ENTRANTS if (run := load_run(results, key))}


def best_challengers(runs: dict[str, Run], count: int = 2) -> list[str]:
    """The challengers with the fewest names that need fixing. Then the fastest."""
    able = [run for key, run in runs.items() if ENTRANTS[key].role == "challenger"]
    return [run.key for run in sorted(able, key=lambda run: (run.trouble, run.seconds))[:count]]


def close_behind(runs: dict[str, Run]) -> list[str]:
    """Challengers that miss the best two by a hair, or only because they are slower."""
    best = best_challengers(runs)
    ranked = best_challengers(runs, len(runs))
    return [key for key in ranked[2:] if runs[key].trouble - runs[best[-1]].trouble <= NARROW]


# ── Judging blind ────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Round:
    """Two names for one photo. Which side is whose is never sent to the page."""

    photo: str
    challenger: str
    left: str
    right: str
    today_is_left: bool

    @property
    def id(self) -> str:
        return f"{self.photo} {self.challenger}"


class Answers:
    """Pairs of names to judge, and the answers so far. The page needs no more than this."""

    def __init__(self, results: Path, rounds: list[Round]):
        self.answers_file = results / "answers.jsonl"
        self.rounds = rounds
        self.answers = self._read_answers()

    def _read_answers(self) -> dict[str, dict]:
        """The last answer for each round. An answer cut short by a crash is asked again."""
        answers = {}
        if self.answers_file.exists():
            for line in self.answers_file.read_text(encoding="utf-8").splitlines():
                try:
                    answer = json.loads(line)
                    answers[answer["round"]] = answer
                except (ValueError, KeyError, TypeError):
                    continue
        return answers

    @property
    def to_ask(self) -> list[Round]:
        """Equal names are a tie, and a missing name loses, so those needn't be asked."""
        return [r for r in self.rounds if r.left and r.right and r.left != r.right]

    def answer(self, number: int, better: str, wrong_left: bool, wrong_right: bool) -> None:
        if better not in ("left", "right", "tie"):
            raise ValueError(better)
        answer = {
            "round": self.to_ask[number].id,
            "better": better,
            "wrong_left": bool(wrong_left),
            "wrong_right": bool(wrong_right),
        }
        with self.answers_file.open("a", encoding="utf-8", newline="\n") as file:
            if file.tell() and not self.answers_file.read_bytes().endswith(b"\n"):
                file.write("\n")
            file.write(json.dumps(answer) + "\n")
        self.answers[answer["round"]] = answer

    @property
    def left_to_do(self) -> int:
        return sum(r.id not in self.answers for r in self.to_ask)


class Judging(Answers):
    def __init__(self, results: Path, challengers: list[str] | None = None):
        self.results = results
        self.runs = all_runs(results)
        plan_file = results / "judging.json"
        plan = read_json(plan_file)
        if plan is None:
            plan = {
                "challengers": self._choose(challengers),
                "seed": random.SystemRandom().random(),
            }
            write_json(plan_file, plan)
        elif challengers and set(challengers) != set(plan["challengers"]):
            raise TestError(
                f"The judging began with {' and '.join(plan['challengers'])}, so it can't change "
                "to others now"
            )
        self.challengers: list[str] = plan["challengers"]
        super().__init__(results, self._rounds(plan["seed"]))

    def _choose(self, wanted: list[str] | None) -> list[str]:
        if TODAY not in self.runs:
            raise TestError(f"Measure {TODAY} first. The others are compared with it")
        missing = [
            key
            for key in wanted or [k for k, e in ENTRANTS.items() if e.role == "challenger"]
            if key not in self.runs or ENTRANTS[key].role != "challenger"
        ]
        if missing:
            raise TestError(f"These have to be measured first: {', '.join(missing)}")
        return wanted or best_challengers(self.runs)

    def _rounds(self, seed: float) -> list[Round]:
        chance = random.Random(seed)
        rounds = []
        for photo, today in self.runs[TODAY].photos.items():
            for challenger in self.challengers:
                other = self.runs[challenger].photos[photo]["name"]
                today_is_left = chance.random() < 0.5
                names = (today["name"], other) if today_is_left else (other, today["name"])
                rounds.append(Round(photo, challenger, *names, today_is_left))
        chance.shuffle(rounds)
        return rounds


# ── The verdict ──────────────────────────────────────────────────────────────


@dataclass
class Score:
    challenger: str
    rounds: int = 0
    wins: int = 0
    ties: int = 0
    wrong: int = 0
    wrong_today: int = 0
    faster: float = 0.0  # 0.25 is 25% less time for each photo

    @property
    def preferred(self) -> float:
        return (self.wins + self.ties / 2) / self.rounds

    @property
    def verdict(self) -> str:
        """The rule from the plan, fixed before any model was measured."""
        if self.wrong > self.wrong_today:
            return "loses, because more of its names are plain wrong"
        if self.preferred >= 0.6:
            return "wins on quality"
        if self.preferred <= 0.4:
            return "loses on quality"
        if self.faster >= 0.25:
            return "wins on speed, with quality a draw"
        return "is a draw, and not 25% faster"

    @property
    def won(self) -> bool:
        return self.verdict.startswith("wins")


def score(judging: Judging, challenger: str) -> Score:
    today, other = judging.runs[TODAY], judging.runs[challenger]
    result = Score(challenger, faster=1 - other.seconds / today.seconds)
    for r in judging.rounds:
        if r.challenger != challenger:
            continue
        result.rounds += 1
        name_today, name_other = (r.left, r.right) if r.today_is_left else (r.right, r.left)
        if not name_today or not name_other:
            result.wrong += not name_other
            result.wrong_today += not name_today
            result.wins += bool(name_other)
            result.ties += not name_today and not name_other
        elif name_today == name_other:
            result.ties += 1
        else:
            answer = judging.answers[r.id]
            sides = ("left", "right") if r.today_is_left else ("right", "left")
            result.wins += answer["better"] == sides[1]
            result.ties += answer["better"] == "tie"
            result.wrong_today += answer[f"wrong_{sides[0]}"]
            result.wrong += answer[f"wrong_{sides[1]}"]
    return result


def report(results: Path) -> str:
    """The outcome in Markdown, without a photo's name, a caption or a folder in it."""
    runs = all_runs(results)
    if not runs:
        raise TestError(f"Nothing was measured yet in {results}")
    lines = [
        "| Entrant | Model | Photos | Seconds per photo | At once | No name | Broke a rule "
        "| Repeated | Peak card memory |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for key, run in runs.items():
        cells = (
            ENTRANTS[key].label,
            run.data["settings"]["model"],
            len(run.photos),
            f"{run.seconds:.2f}",
            run.data["photos_at_once"],
            run.errors,
            run.broken,
            run.repeated,
            memory(run),
        )
        lines.append("| " + " | ".join(str(cell).replace("|", "/") for cell in cells) + " |")
    lines.append("")
    if not (results / "judging.json").exists():
        ready = best_challengers(runs)
        lines.append(f"Not judged yet. The best two by these numbers: {', '.join(ready) or 'none'}")
        if close := close_behind(runs):
            lines.append(
                f"That is a narrow lead over {', '.join(close)}. Use --challengers to judge those "
                "as well."
            )
        return "\n".join(lines)
    judging = Judging(results)
    if judging.left_to_do:
        lines.append(f"Not judged yet: {judging.left_to_do} of {len(judging.to_ask)} pairs to go.")
        return "\n".join(lines)
    scores = [score(judging, challenger) for challenger in judging.challengers]
    lines += [
        "| Against today's setup | Preferred | Ties | Plain wrong | Today's plain wrong "
        "| Time saved | Outcome |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for s in scores:
        lines.append(
            f"| {ENTRANTS[s.challenger].label} | {s.preferred:.0%} of {s.rounds} | {s.ties} "
            f"| {s.wrong} | {s.wrong_today} | {s.faster:.0%} | It {s.verdict} |"
        )
    winners = sorted((s for s in scores if s.won), key=lambda s: (-s.preferred, s.wrong, -s.faster))
    lines.append("")
    lines.append(
        f"**The winner: {ENTRANTS[winners[0].challenger].label}.**"
        if winners
        else "**No challenger won against today's setup.**"
    )
    return "\n".join(lines)


# ── The command ──────────────────────────────────────────────────────────────


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    shared = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    shared.add_argument(
        "--results",
        type=Path,
        default=data_folder() / "model-test",
        help="Folder for the results. Not in the repository, because names can say a lot about "
        "photos. Default: %(default)s",
    )
    commands = parser.add_subparsers(dest="action", required=True)

    run = commands.add_parser(
        "run",
        parents=[shared],
        allow_abbrev=False,
        help="Measure one model. Options such as --server and --start-server work as in dubframe.",
    )
    run.add_argument("entrant", choices=ENTRANTS)
    run.add_argument("--photos", type=Path, required=True, help="Folder with the test photos.")
    run.add_argument("--limit", type=int, default=0, help="Photos to use, for the small check.")
    run.add_argument("--again", action="store_true", help="Replace an earlier measurement.")

    judge = commands.add_parser(
        "judge", parents=[shared], allow_abbrev=False, help="Choose the better names, blind."
    )
    judge.add_argument("--challengers", nargs="+", choices=ENTRANTS, help="Default: the best two.")
    judge.add_argument("--no-browser", action="store_true", help="Only print the address.")

    commands.add_parser(
        "report", parents=[shared], allow_abbrev=False, help="Show the numbers and the outcome."
    )

    args, rest = parser.parse_known_args(argv)
    if rest and args.action != "run":
        parser.error(f"unrecognized arguments: {' '.join(rest)}")
    args.results = args.results.absolute()
    signal.signal(signal.SIGINT, shutdown.handle_signal)
    logging.basicConfig(format="%(levelname)s: %(message)s", level=logging.WARNING)
    try:
        if args.action == "run":
            run_entrant(args, rest)
        elif args.action == "judge":
            from judging_page import serve  # beside this file

            judging = Judging(args.results, args.challengers)
            folder = Path(read_json(args.results / "photos.json")["folder"])
            photos = check_photos(folder, args.results)
            serve(judging, photos, open_browser=not args.no_browser)
            print(report(args.results))
        else:
            print(report(args.results))
    except TestError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return cli.STOPPED
    return 0


if __name__ == "__main__":
    sys.exit(main())
