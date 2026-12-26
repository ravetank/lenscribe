"""Compare llama.cpp's Vulkan build with its CUDA build, on the same photos, model and card.

docs/engine-test.md says how, and what decides. Everything stays on this computer. The photos are
only read.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import os
import random
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from compare_models import (
    Answers,
    Round,
    Run,
    TestError,
    check_photos,
    measure,
    memory,
    read_json,
    write_json,
)

from dubframe import cli, shutdown
from dubframe.folders import data_folder

CUDA, VULKAN = "cuda", "vulkan"
DEVICES = {CUDA: "CUDA", VULKAN: "Vulkan"}  # what llama.cpp calls a card, before its number
NO_CARD = "none"
SLOWER_ALLOWED = 0.25
WARM_UP = 8  # Vulkan prepares its programs for the card the first time each is needed
# What both runs on a card must share. Otherwise the difference could come from something else.
SAME = ("build", "card", "model_file", "model_sha256", "mmproj_file", "mmproj_sha256", "context")


# ── Starting the right engine on the right card ──────────────────────────────


def program(server: Path) -> list[str]:
    return [str(server)]


def ask(server: Path, question: str) -> str:
    """What llama-server prints for an option that only prints something."""
    try:
        said = subprocess.run(
            [*program(server), question],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,  # --version goes there
            timeout=120,
            check=True,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise TestError(f"{server} {question} didn't work: {exc}") from exc
    return said.stdout.decode("utf-8", "replace")


def build_of(server: Path) -> str:
    """The release, such as "b12939, commit 1234abc"."""
    found = re.search(r"build (\d+), commit (\w+)", ask(server, "--version"))
    if not found:
        raise TestError(f"{server} doesn't say which build it is")
    return f"b{found[1]}, commit {found[2]}"


def find_card(server: Path, engine: str, wanted: str) -> tuple[str, str]:
    """llama.cpp's own name for the card, such as Vulkan1, and what the card is called."""
    listed = re.findall(
        r"^\s+(\S+): (.+) \(\d+ MiB, \d+ MiB free\)", ask(server, "--list-devices"), re.M
    )
    if not listed:
        raise TestError(f"{server} sees no graphics card")
    ours = [
        (device, card)
        for device, card in listed
        if re.fullmatch(DEVICES[engine] + r"\d+", device) and wanted.lower() in card.lower()
    ]
    if len(ours) != 1:
        cards = ", ".join(f"{device} is {card}" for device, card in listed)
        raise TestError(
            f"{len(ours)} cards fit --card {wanted!r} with {engine}, not 1. It sees: {cards}"
        )
    return ours[0]


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def join(words: list[str]) -> str:
    return subprocess.list2cmdline(words) if os.name == "nt" else shlex.join(words)


def where_it_ran(log: str, device: str | None) -> None:
    """Make sure from the server's own log that the model and its vision part were on the card.

    llama.cpp goes on with the processor when it can't use a card, and would only seem slow.
    """
    used = set(re.findall(r"using device (\S+) \(", log))
    layers = re.findall(r"offloaded (\d+)/(\d+) layers to GPU", log)
    vision = set(re.findall(r"using (\S+) backend", log))
    wanted = {device} if device else set()
    if used != wanted:
        raise TestError(f"The model ran on {sorted(used) or 'no card'}, not on {device or 'none'}")
    if device and (not layers or any(done != total for done, total in layers)):
        raise TestError(f"Not all of the model was on {device}: {layers or 'nothing said'}")
    if vision != {device or "CPU"}:
        raise TestError(
            f"The vision part ran on {sorted(vision) or 'something unsaid'}, "
            f"not on {device or 'the processor'}"
        )


def sha256(file: Path) -> str:
    with file.open("rb") as opened:
        return hashlib.file_digest(opened, "sha256").hexdigest()


# ── Measuring ────────────────────────────────────────────────────────────────


def slug(card: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", card.lower()).strip("-")


def file_of(results: Path, card: str, engine: str, repeat: bool = False) -> Path:
    return results / f"engine-{slug(card)}-{engine}{'-repeat' if repeat else ''}.json"


def run_engine(args: argparse.Namespace) -> None:
    on_card = args.card != NO_CARD
    if args.limit and on_card:
        raise TestError("--limit is only for --card none, because the others are compared")
    if args.engine == CUDA and not on_card:
        raise TestError("--card none is only for the Vulkan build, which has to work without one")
    for file in (args.llama_server, args.model, args.mmproj):
        if not file.is_file():
            raise TestError(f"There is no file {file}")
    done = file_of(args.results, args.card, args.engine, args.repeat)
    if done.exists() and not args.again:
        raise TestError(f"That was measured before. Add --again to replace {done}")
    if args.again and (args.results / "judging.json").exists():
        raise TestError(
            "Names of this test were judged already, so nothing can be measured again. Start "
            "over with another --results"
        )
    photos = check_photos(args.photos, args.results)
    if args.limit:
        photos = dict(list(photos.items())[: args.limit])

    device, card = find_card(args.llama_server, args.engine, args.card) if on_card else (None, None)
    setup = {
        "engine": args.engine,
        "build": build_of(args.llama_server),
        "card": card or NO_CARD,
        "model_file": args.model.name,
        "model_sha256": sha256(args.model),
        "mmproj_file": args.mmproj.name,
        "mmproj_sha256": sha256(args.mmproj),
        "context": args.context,
        "at_once": args.at_once,
    }
    first = read_json(file_of(args.results, args.card, args.engine)) if args.repeat else None
    if args.repeat and first is None:
        raise TestError("--repeat measures the same thing once more, so measure it once first")
    others = [first, read_json(file_of(args.results, args.card, other_than(args.engine)))]
    for other in filter(None, others):
        must_match(setup, other["setup"])

    port = free_port()  # never a server that was running already
    words = [
        *program(args.llama_server),
        *("--model", str(args.model), "--mmproj", str(args.mmproj)),
        *("--ctx-size", str(args.context), "--parallel", str(args.at_once)),
        *("--device", device or "none", "--mmproj-device", device or "none"),
        *("--n-gpu-layers", "99" if device else "0"),
        *("--host", "127.0.0.1", "--port", str(port)),
        *("--log-verbosity", "4"),  # from here it says which card it uses
    ]
    options = cli.parse_args(
        ["--probe", "--engine", "server", "--server", f"http://127.0.0.1:{port}"]
        + ["--start-server", join(words)]
    )
    log_kept = done.with_suffix(".log")

    def is_right_engine(engine) -> None:
        shutil.copyfile(data_folder() / "server.log", log_kept)
        where_it_ran(log_kept.read_text(encoding="utf-8", errors="replace"), device)
        if engine.settings["model"] != args.model.name:
            raise TestError(f"The model that answers is {engine.settings['model']}")
        print(f"Measuring {args.engine} on {card or 'the processor'}: {args.model.name}")

    try:
        measured = measure(
            options, photos, args.results, done.stem, is_right_engine, WARM_UP * on_card
        )
    finally:
        if (data_folder() / "server.log").exists():
            shutil.copyfile(data_folder() / "server.log", log_kept)
    check_photos(args.photos, args.results)  # proves that the photos are as they were
    write_json(done, {"setup": setup, **measured})
    run = Run(done.stem, read_json(done))
    print(f"{run.seconds:.2f} s per photo, {run.trouble} faults. Peak memory: {memory(run)}")


def other_than(engine: str) -> str:
    return VULKAN if engine == CUDA else CUDA


def must_match(ours: dict, theirs: dict) -> None:
    different = [key for key in (*SAME, "at_once") if ours[key] != theirs[key]]
    if different:
        said = ", ".join(f"{key} was {theirs[key]} and is {ours[key]}" for key in different)
        raise TestError(f"The runs on one card have to be alike, but {said}")


# ── Comparing and judging ────────────────────────────────────────────────────


@dataclass
class Card:
    """Everything measured on one card."""

    key: str
    cuda: Run
    vulkan: Run
    cuda_repeat: Run | None
    vulkan_repeat: Run | None

    @property
    def name(self) -> str:
        return self.cuda.data["setup"]["card"]


def same_names(one: Run, other: Run) -> int:
    return sum(row["name"] == other.photos[photo]["name"] for photo, row in one.photos.items())


def all_cards(results: Path) -> list[Card]:
    cards = []
    for file in sorted(results.glob(f"engine-*-{CUDA}.json")):
        key = file.stem.removeprefix("engine-").removesuffix(f"-{CUDA}")
        runs = []
        for engine, repeat in ((CUDA, 0), (VULKAN, 0), (CUDA, 1), (VULKAN, 1)):
            found = file_of(results, key, engine, bool(repeat))
            data = read_json(found)
            runs.append(data and Run(found.stem, data))
        if runs[1]:
            must_match(runs[0].data["setup"], runs[1].data["setup"])
            cards.append(Card(key, *runs))
    return cards


class EngineJudging(Answers):
    """Both names of every photo that the two builds named differently."""

    def __init__(self, results: Path):
        self.cards = all_cards(results)
        if not self.cards:
            raise TestError("Measure cuda and vulkan on the same card first")
        plan_file = results / "judging.json"
        plan = read_json(plan_file)
        keys = [card.key for card in self.cards]
        if plan is None:
            plan = {"cards": keys, "seed": random.SystemRandom().random()}
            write_json(plan_file, plan)
        elif plan["cards"] != keys:
            raise TestError(f"The judging began with {plan['cards']}, and now there is {keys}")
        chance = random.Random(plan["seed"])
        rounds = []
        for card in self.cards:
            for photo, row in card.cuda.photos.items():
                cuda_is_left = chance.random() < 0.5
                names = row["name"], card.vulkan.photos[photo]["name"]
                # Round calls the known one "today" and the new one the challenger.
                rounds.append(
                    Round(photo, card.key, *(names if cuda_is_left else names[::-1]), cuda_is_left)
                )
        chance.shuffle(rounds)
        super().__init__(results, rounds)

    def newly_wrong(self, card: Card) -> int:
        """Photos that Vulkan named plainly wrong, or not at all, and CUDA didn't."""
        count = 0
        for r in self.rounds:
            if r.challenger != card.key:
                continue
            cuda, vulkan = (r.left, r.right) if r.today_is_left else (r.right, r.left)
            if not cuda or not vulkan:
                count += bool(cuda)
            elif cuda != vulkan:
                answer = self.answers[r.id]
                sides = ("left", "right") if r.today_is_left else ("right", "left")
                count += answer[f"wrong_{sides[1]}"] and not answer[f"wrong_{sides[0]}"]
        return count


def verdict(card: Card, newly_wrong: int) -> list[tuple[bool, str]]:
    """The rule from the plan, MOD-18, fixed before anything was measured."""
    slower = card.vulkan.seconds / card.cuda.seconds - 1
    return [
        (
            card.vulkan.trouble <= card.cuda.trouble,
            f"faulty names: {card.vulkan.trouble} with Vulkan and {card.cuda.trouble} with CUDA",
        ),
        (newly_wrong == 0, f"plainly wrong only with Vulkan: {newly_wrong}"),
        (
            slower <= SLOWER_ALLOWED,
            f"time for each photo: {slower:+.0%} with Vulkan, and at most "
            f"{SLOWER_ALLOWED:+.0%} is allowed",
        ),
    ]


def report(results: Path) -> str:
    """The outcome in Markdown, without a photo's name, a caption or a folder in it."""
    files = [f for f in sorted(results.glob("engine-*.json"))]
    if not files:
        raise TestError(f"Nothing was measured yet in {results}")
    lines = [
        "| Card | Engine | Model | Build | Photos | Seconds per photo | No name | Broke a rule "
        "| Repeated | Peak card memory |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for file in files:
        run = Run(file.stem, read_json(file))
        setup = run.data["setup"]
        again = ", once more" if file.stem.endswith("-repeat") else ""
        cells = (
            setup["card"],
            setup["engine"] + again,
            setup["model_file"],
            setup["build"].partition(",")[0],
            len(run.photos),
            f"{run.seconds:.2f}",
            run.errors,
            run.broken,
            run.repeated,
            memory(run),
        )
        lines.append("| " + " | ".join(str(cell).replace("|", "/") for cell in cells) + " |")
    cards = all_cards(results)
    for card in cards:
        total = len(card.cuda.photos)
        lines += ["", f"{card.name}:"]
        lines.append(
            f"- Vulkan and CUDA gave the same name for {same_names(card.cuda, card.vulkan)} "
            f"of {total} photos"
        )
        for engine, first, second in (
            ("CUDA", card.cuda, card.cuda_repeat),
            ("Vulkan", card.vulkan, card.vulkan_repeat),
        ):
            if second:
                lines.append(
                    f"- {engine} gave its own name again for {same_names(first, second)} of {total}"
                )
    lines.append("")
    if not cards:
        lines.append("Nothing to compare yet: no card has a run with both engines.")
        return "\n".join(lines)
    if not (results / "judging.json").exists():
        lines.append("Not judged yet.")
        return "\n".join(lines)
    judging = EngineJudging(results)
    if judging.left_to_do:
        lines.append(f"Not judged yet: {judging.left_to_do} of {len(judging.to_ask)} pairs to go.")
        return "\n".join(lines)
    all_good = True
    for card in cards:
        checks = verdict(card, judging.newly_wrong(card))
        good = all(passed for passed, _ in checks)
        all_good &= good
        lines.append(f"**{card.name}: {'passes' if good else 'fails'}**")
        lines += [f"- {'Passes' if passed else 'Fails'}, {said}" for passed, said in checks]
        lines.append("")
    lines.append(
        f"**Vulkan {'is good enough' if all_good else 'is not good enough'} on "
        f"{' and '.join(card.name for card in cards)}.**"
    )
    return "\n".join(lines)


# ── The command ──────────────────────────────────────────────────────────────


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    shared = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    shared.add_argument(
        "--results",
        type=Path,
        default=data_folder() / "engine-test",
        help="Folder for the results. Not in the repository, because names can say a lot about "
        "photos. Default: %(default)s",
    )
    commands = parser.add_subparsers(dest="action", required=True)
    run = commands.add_parser(
        "run", parents=[shared], allow_abbrev=False, help="Measure one engine on one card."
    )
    run.add_argument("engine", choices=DEVICES)
    run.add_argument("--card", required=True, help='Part of its name, such as "RTX 3090", or none.')
    run.add_argument("--llama-server", type=Path, required=True, help="The engine's program.")
    run.add_argument("--model", type=Path, required=True, help="The model's .gguf file.")
    run.add_argument("--mmproj", type=Path, required=True, help="Its vision file.")
    run.add_argument("--photos", type=Path, required=True, help="Folder with the test photos.")
    run.add_argument("--context", type=int, default=16384, help="Default: %(default)s")
    run.add_argument("--at-once", type=int, default=4, help="Photos at a time. Default: 4")
    run.add_argument("--repeat", action="store_true", help="Measure the same once more.")
    run.add_argument("--limit", type=int, default=0, help="Photos to use, with --card none.")
    run.add_argument("--again", action="store_true", help="Replace an earlier measurement.")
    judge = commands.add_parser(
        "judge", parents=[shared], allow_abbrev=False, help="Mark plainly wrong names, blind."
    )
    judge.add_argument("--no-browser", action="store_true", help="Only print the address.")
    commands.add_parser(
        "report", parents=[shared], allow_abbrev=False, help="Show the numbers and the outcome."
    )

    args = parser.parse_args(argv)
    args.results = args.results.absolute()
    signal.signal(signal.SIGINT, shutdown.handle_signal)
    logging.basicConfig(format="%(levelname)s: %(message)s", level=logging.WARNING)
    try:
        if args.action == "run":
            run_engine(args)
            return 0
        if args.action == "judge":
            from judging_page import serve  # beside this file

            judging = EngineJudging(args.results)
            folder = Path(read_json(args.results / "photos.json")["folder"])
            serve(judging, check_photos(folder, args.results), open_browser=not args.no_browser)
        print(report(args.results))
    except TestError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return cli.STOPPED
    return 0


if __name__ == "__main__":
    sys.exit(main())
