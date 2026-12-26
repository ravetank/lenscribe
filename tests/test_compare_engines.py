"""The test of the built-in engine compares like with like, on the card it says, and stays blind."""

import json
import os
import subprocess
import sys
from pathlib import Path

import compare_engines as ce
import compare_models as cm
import pytest
from helpers import make_image, snapshot

HERE = Path(__file__).parent
BIG, SMALL = "RTX 3090", "GTX 1070"


@pytest.fixture
def results(work, monkeypatch):
    monkeypatch.setattr(cm.shutil, "which", lambda _name: None)  # no nvidia-smi
    monkeypatch.setattr(ce, "program", lambda _s: [sys.executable, str(HERE / "stand_in_llama.py")])
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(HERE), str(HERE / "stubs")]))
    return work / "results"


@pytest.fixture
def files(work):
    folder = work / "files"
    folder.mkdir()
    for name in ("llama-server", "Model-9B.gguf", "mmproj-F16.gguf"):
        (folder / name).write_text(name, encoding="utf-8")
    return folder


@pytest.fixture
def measure(results, photos, files, monkeypatch):
    def _measure(engine, card=BIG, *more, **how):
        how.setdefault("called", ce.DEVICES[engine])
        monkeypatch.setenv("STAND_IN_LLAMA", json.dumps(how))
        options = {
            "--card": card,
            "--llama-server": files / "llama-server",
            "--model": files / "Model-9B.gguf",
            "--mmproj": files / "mmproj-F16.gguf",
            "--photos": photos,
            "--results": results,
        }
        words = [str(word) for pair in options.items() for word in pair]
        return ce.main(["run", engine, *words, *more])

    return _measure


@pytest.fixture
def three(photos):
    for name, colour in (("a.png", "red"), ("b.png", "green"), ("c.png", "blue")):
        make_image(photos / name, colour)
    return photos


def save(results, engine, names, card=BIG, seconds=1.0, repeat=False, **setup):
    """A finished measurement with these names, one for each photo."""
    rows = {
        f"{number:03}": {"said": name, "name": name, "broken_rules": [], "error": ""}
        for number, name in enumerate(names, start=1)
    }
    alike = {key: "same" for key in ce.SAME} | {"card": card, "at_once": 4, "engine": engine}
    cm.write_json(
        ce.file_of(results, card, engine, repeat),
        {
            "setup": alike | setup,
            "settings": {"model": "m.gguf"},
            "photos_at_once": 4,
            "seconds_per_photo": seconds,
            "gpu_memory": [],
            "photos": rows,
        },
    )


# ── Measuring ────────────────────────────────────────────────────────────────


def test_each_engine_is_measured_on_the_card_asked_for(measure, three, results, files):
    before = snapshot(three)
    assert measure("cuda", SMALL) == 0
    assert measure("vulkan", SMALL) == 0
    assert measure("vulkan", SMALL, "--repeat") == 0
    assert snapshot(three) == before
    data = cm.read_json(results / "engine-gtx-1070-vulkan.json")
    assert data["setup"]["card"] == "NVIDIA GeForce GTX 1070"
    assert data["setup"]["build"] == "b12939, commit abc1234"
    assert data["setup"]["model_file"] == "Model-9B.gguf"
    assert len(data["photos"]) == 3
    assert data["photos_at_once"] == 4
    log = (results / "engine-gtx-1070-vulkan.log").read_text(encoding="utf-8")
    assert "using device Vulkan1 " in log, "the second card"
    assert (results / "engine-gtx-1070-vulkan-repeat.json").exists()
    assert not list(results.glob("*.part*"))


def test_the_command_puts_everything_on_one_card(measure, three, monkeypatch):
    seen = []

    def refuse(options):
        seen.append(options)
        raise cm.EngineError("not today")

    monkeypatch.setattr(cm.cli, "open_engine", refuse)
    assert measure("vulkan", SMALL, "--context", "8192", "--at-once", "2") == 1
    command = seen[0].start_server
    for part in (
        "--device Vulkan1 --mmproj-device Vulkan1 --n-gpu-layers 99",
        "--ctx-size 8192 --parallel 2",
        "--host 127.0.0.1",
        "--log-verbosity 4",
    ):
        assert part in command
    assert seen[0].server.startswith("http://127.0.0.1:")
    assert seen[0].server.rpartition(":")[2] in command, "the server it starts, and no other"


def test_without_a_card_it_must_run_on_the_processor(measure, three, results):
    assert measure("vulkan", "none", "--limit", "2") == 0
    data = cm.read_json(results / "engine-none-vulkan.json")
    assert data["setup"]["card"] == "none"
    assert len(data["photos"]) == 2
    assert measure("cuda", "none") == 1
    assert measure("vulkan", "none", "--again", vision_on="Vulkan0") == 1
    assert measure("vulkan", BIG, "--limit", "2") == 1, "the others are compared"


@pytest.mark.parametrize(
    ("how", "said"),
    [
        ({"runs_on": "Vulkan1"}, "ran on ['Vulkan1'], not on Vulkan0"),
        ({"layers": 20}, "Not all of the model was on Vulkan0"),
        ({"vision_on": "CPU"}, "vision part ran on ['CPU'], not on Vulkan0"),
        ({"model_path": "/models/Other.gguf"}, "The model that answers is Other.gguf"),
        ({"cards": []}, "sees no graphics card"),
        ({"cards": ["AMD Radeon RX 7600"]}, "0 cards fit --card 'RTX 3090' with vulkan"),
        ({"cards": ["RTX 3090", "RTX 3090 Ti"]}, "2 cards fit"),
        ({"called": "CUDA"}, "0 cards fit --card 'RTX 3090' with vulkan"),
    ],
)
def test_anything_but_what_was_asked_for_is_not_saved(measure, three, results, capsys, how, said):
    assert measure("vulkan", **how) == 1
    assert said in capsys.readouterr().err
    assert not list(results.glob("engine-*.json"))


@pytest.mark.parametrize(
    ("options", "how", "said"),
    [
        ([], {"build": 12940}, "build was b12939"),
        (["--context", "8192"], {}, "context was 16384 and is 8192"),
        (["--at-once", "2"], {}, "at_once was 4 and is 2"),
    ],
)
def test_the_two_engines_must_be_alike(measure, three, capsys, options, how, said):
    assert measure("cuda") == 0
    assert measure("vulkan", BIG, *options, **how) == 1
    assert said in capsys.readouterr().err


def test_another_file_with_the_same_name_is_noticed(measure, three, files, capsys):
    assert measure("cuda") == 0
    (files / "mmproj-F16.gguf").write_text("changed", encoding="utf-8")
    assert measure("vulkan") == 1
    assert "mmproj_sha256 was" in capsys.readouterr().err


def test_a_measurement_is_kept(measure, three, results, capsys):
    assert measure("cuda", BIG, "--repeat") == 1
    assert "measure it once first" in capsys.readouterr().err
    assert measure("cuda") == 0
    assert measure("cuda") == 1
    assert measure("cuda", BIG, "--again") == 0
    (results / "judging.json").write_text("{}", encoding="utf-8")
    assert measure("cuda", BIG, "--again") == 1


def test_the_first_photos_are_named_once_without_counting(measure, three, results, monkeypatch):
    warmed = []
    name = cm.name_uncounted
    monkeypatch.setattr(cm, "name_uncounted", lambda e, p: (warmed.append(p.name), name(e, p)))
    assert measure("vulkan") == 0
    assert sorted(warmed) == ["a.png", "b.png", "c.png"]
    assert len(cm.read_json(results / "engine-rtx-3090-vulkan.json")["photos"]) == 3


def test_the_log_of_a_failed_start_is_kept(measure, three, results, capsys):
    assert measure("vulkan", fails=True) == 1
    assert "out of memory" in capsys.readouterr().err
    log = results / "engine-rtx-3090-vulkan.log"
    assert "out of memory" in log.read_text(encoding="utf-8")


def test_a_photo_that_changed_meanwhile_spoils_the_run(measure, three, results, monkeypatch):
    real = ce.measure

    def meanwhile(*given):
        done = real(*given)
        make_image(three / "a.png", "blue")
        return done

    monkeypatch.setattr(ce, "measure", meanwhile)
    assert measure("vulkan") == 1
    assert not list(results.glob("engine-*.json"))


def test_the_real_program_is_run_as_it_is():
    assert ce.program(Path("llama-server.exe")) == ["llama-server.exe"]


def test_a_program_that_fails_is_explained(files, monkeypatch):
    monkeypatch.setattr(ce, "program", lambda _s: [sys.executable, "-c", "raise SystemExit(3)"])
    with pytest.raises(cm.TestError, match="--version didn't work"):
        ce.build_of(files / "llama-server")
    monkeypatch.setattr(ce, "program", lambda _s: [sys.executable, "-c", "print('hello')"])
    with pytest.raises(cm.TestError, match="which build"):
        ce.build_of(files / "llama-server")


# ── The rule and the judging ─────────────────────────────────────────────────


def judge(results, wrong):
    judging = ce.EngineJudging(results)
    for number, r in enumerate(judging.to_ask):
        judging.answer(number, "tie", r.left in wrong, r.right in wrong)
    return ce.EngineJudging(results)  # read back, as after a restart


def test_only_different_names_are_asked(results):
    save(results, "cuda", ["same", "", "c-one", "c-two"])
    save(results, "vulkan", ["same", "v-only", "", "v-two"])
    judging = ce.EngineJudging(results)
    assert [{r.left, r.right} for r in judging.to_ask] == [{"c-two", "v-two"}]


@pytest.mark.parametrize(
    ("wrong", "count"),
    [
        (set(), 0),
        ({"v-1"}, 1),
        ({"c-1"}, 0),
        ({"v-1", "c-1"}, 0),
        ({f"v-{n}" for n in range(30)}, 30),
        ({f"c-{n}" for n in range(30)}, 0),
    ],
)
def test_names_that_only_vulkan_got_wrong(results, wrong, count):
    save(results, "cuda", [f"c-{n}" for n in range(30)])
    save(results, "vulkan", [f"v-{n}" for n in range(30)])
    judging = judge(results, wrong)
    assert judging.newly_wrong(judging.cards[0]) == count
    assert 3 < sum(r.today_is_left for r in judging.rounds) < 27, "the sides are mixed"


def test_a_missing_name_is_wrong_too(results):
    save(results, "cuda", ["a-b", "", ""])
    save(results, "vulkan", ["", "c-d", ""])
    judging = judge(results, set())
    assert judging.newly_wrong(judging.cards[0]) == 1


@pytest.mark.parametrize(
    ("trouble", "newly_wrong", "seconds", "passed"),
    [
        ((0, 0), 0, 1.0, [True, True, True]),
        ((1, 1), 0, 1.25, [True, True, True]),
        ((0, 1), 0, 1.0, [False, True, True]),
        ((2, 1), 0, 0.5, [True, True, True]),
        ((0, 0), 1, 1.0, [True, False, True]),
        ((0, 0), 0, 1.26, [True, True, False]),
    ],
)
def test_the_rule_from_the_plan(results, trouble, newly_wrong, seconds, passed):
    for engine, count in zip(("cuda", "vulkan"), trouble, strict=True):
        names = [f"{engine}-{n}" for n in range(5 - count)] + [""] * count
        save(results, engine, names, seconds=seconds if engine == "vulkan" else 1.0)
    (card,) = ce.all_cards(results)
    assert [ok for ok, _ in ce.verdict(card, newly_wrong)] == passed


def test_the_report_has_an_outcome_for_each_card_and_no_private_name(results):
    for card in (BIG, SMALL):
        save(results, "cuda", ["secret-party", "same"], card)
        save(results, "vulkan", ["secret-dance", "same"], card, 1.5 if card == SMALL else 1.0)
    save(results, "cuda", ["secret-party", "same"], repeat=True)
    save(results, "vulkan", ["x-y"], "none")
    assert "Not judged yet" in ce.report(results)
    ce.EngineJudging(results)
    assert "2 of 2 pairs to go" in ce.report(results)
    judge(results, set())
    text = ce.report(results)
    assert "same name for 1 of 2 photos" in text
    assert "CUDA gave its own name again for 2 of 2" in text
    assert f"**{BIG}: passes**" in text
    assert f"**{SMALL}: fails**" in text
    assert "- Fails, time for each photo: +50% with Vulkan" in text
    assert "is not good enough on GTX 1070 and RTX 3090" in text
    for private in ("secret", "party", "dance", str(results)):
        assert private not in text


def test_both_cards_have_to_pass(results):
    for card in (BIG, SMALL):
        save(results, "cuda", ["a-b"], card)
        save(results, "vulkan", ["a-b"], card)
    judge(results, set())
    assert "**Vulkan is good enough on GTX 1070 and RTX 3090.**" in ce.report(results)


def test_nothing_new_joins_once_the_judging_began(results):
    save(results, "cuda", ["a-b"])
    with pytest.raises(cm.TestError, match="Measure cuda and vulkan"):
        ce.EngineJudging(results)
    save(results, "vulkan", ["c-d"])
    ce.EngineJudging(results)
    save(results, "cuda", ["a-b"], SMALL)
    save(results, "vulkan", ["c-d"], SMALL)
    with pytest.raises(cm.TestError, match="The judging began with"):
        ce.EngineJudging(results)


def test_from_start_to_end(measure, three, results, capsys):
    assert ce.main(["report", "--results", str(results)]) == 1
    for engine in ("cuda", "vulkan"):
        assert measure(engine) == 0
    assert "no card has a run with both" not in ce.report(results)
    # The stand-in says the same with both, so there is nothing to ask.
    assert ce.main(["judge", "--results", str(results), "--no-browser"]) == 0
    assert f"NVIDIA GeForce {BIG}" in capsys.readouterr().out


def test_the_program_runs_by_itself():
    tool = HERE.parent / "tools" / "compare_engines.py"
    said = subprocess.run([sys.executable, str(tool), "run", "--help"], capture_output=True)
    assert said.returncode == 0 and b"--llama-server" in said.stdout
