"""The test that chooses the default model measures fairly, stays blind and changes no photo."""

import http.client
import json
import subprocess
import threading
import types

import compare_models as cm
import judging_page
import pytest
import torch
from helpers import make_image, snapshot
from PIL import Image

from dubframe import shutdown

TODAY = cm.TODAY


@pytest.fixture
def results(work, monkeypatch):
    monkeypatch.setattr(cm.shutil, "which", lambda _name: None)  # no graphics card
    return work / "results"


@pytest.fixture
def measure(server, photos, results):
    def _measure(entrant, *more, photos=photos):
        name = cm.ENTRANTS[entrant].model
        server.model_path = f"/models/{name}-Instruct-Q4_K_M.gguf"
        options = [] if entrant == TODAY else ["--server", server.url]
        folders = ["--photos", str(photos), "--results", str(results)]
        return cm.main(["run", entrant, *folders, *options, *more])

    return _measure


def save_run(results, key, names, seconds=1.0, broken=()):
    """A finished measurement with these names, one for each photo."""
    rows = {
        f"{number:03}": {
            "said": name,
            "name": name,
            "broken_rules": ["capitals"] if number in broken else [],
            "error": "" if name else "it failed",
        }
        for number, name in enumerate(names, start=1)
    }
    cm.write_json(
        results / f"run-{key}.json",
        {
            "entrant": key,
            "settings": {"model": f"{key}.gguf"},
            "photos_at_once": 1,
            "loading_seconds": 1,
            "seconds_per_photo": seconds,
            "gpu_memory": [],
            "photos": rows,
        },
    )


# ── The rules for a name ─────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "caption",
    [
        "red fox standing in deep snow",
        "road sign saying no parking after 9pm",
        "mother's birthday cake with blue candles",
        "caf\u00e9 terrace, two empty chairs",
        "photosynthesis diagram on a classroom wall",
    ],
)
def test_names_that_follow_the_rules(caption):
    assert cm.broken_rules(caption) == []


@pytest.mark.parametrize(
    ("caption", "rule"),
    [
        ("red fox", "2 words"),
        ("one two three four five six seven eight nine ten eleven", "11 words"),
        ("Red fox standing in snow", "capitals"),
        ("photo of a red fox", "says photo"),
        ("two screenshots of a game", "says screenshot"),
        ("red fox in snow 640x480", "dimensions"),
        ("red fox in snow 2024-05-01", "a date"),
        ("red fox in snow.jpg", "a file extension"),
        ("red fox standing in snow.", "sentence punctuation"),
        ('sign saying "no parking" here', "quotes"),
        ("red fox in snow \U0001f98a", "an emoji"),
        ("", "0 words"),
    ],
)
def test_names_that_break_a_rule(caption, rule):
    assert any(rule in broken for broken in cm.broken_rules(caption))


# ── Measuring ────────────────────────────────────────────────────────────────


def test_a_model_is_measured_and_photos_stay_the_same(measure, server, photos, results, capsys):
    make_image(photos / "a.png", "red")
    make_image(photos / "sub" / "b.png", "green")
    make_image(photos / "c.png", "blue")
    before = snapshot(photos)
    server.answer = lambda _body: '{"name": "Red Photo"}' if len(server.requests) < 3 else None

    assert measure("qwen3.5-9b-q8") == 0

    assert snapshot(photos) == before, "nothing changed or was added among the photos"
    run = cm.load_run(results, "qwen3.5-9b-q8")
    assert len(run.photos) == 3
    assert run.data["photos_at_once"] == 4
    assert run.data["settings"]["model"] == "Qwen3.5-9B-Instruct-Q4_K_M.gguf"
    assert run.seconds > 0
    assert run.broken >= 1
    assert not list(results.glob("*.part*"))
    said = capsys.readouterr().out
    assert "there are 3 photos, and the plan asks for 100" in said
    assert "not measured" in said, "no graphics card here"


def test_today_uses_the_old_settings_whatever_else_is_asked(measure, photos, results, monkeypatch):
    monkeypatch.setattr(torch.cuda, "available", True)
    make_image(photos / "a.png")
    assert measure(TODAY, "--max-new-tokens", "500") == 0
    settings = cm.load_run(results, TODAY).data["settings"]
    assert settings["engine"] == "transformers"
    assert settings["max_new_tokens"] == 32
    assert settings["quant"] == "4bit"


def test_the_wrong_model_is_not_measured(measure, server, photos, results, capsys):
    make_image(photos / "a.png")
    assert measure("qwen3.5-9b-q8") == 0
    server.model_path = "/models/Qwen3.5-4B-Q4_K_M.gguf"
    folders = ["--photos", str(photos), "--results", str(results)]
    assert cm.main(["run", "qwen3.8-27b-q4", *folders, "--server", server.url]) == 1
    assert "is about Qwen3.8-27B, but the model that answers is Qwen3.5-4B" in (
        capsys.readouterr().err
    )
    assert not (results / "run-qwen3.8-27b-q4.json").exists()


def test_every_model_must_see_the_same_photos(measure, photos, capsys):
    make_image(photos / "a.png", "red")
    assert measure("qwen3-vl-8b-q4") == 0
    make_image(photos / "a.png", "blue")
    assert measure("qwen3.5-4b-q4") == 1
    assert "for example a.png" in capsys.readouterr().err


def test_results_never_go_among_the_photos(server, photos, capsys):
    make_image(photos / "a.png")
    before = snapshot(photos)
    for inside in (photos, photos / "results"):
        options = ["--photos", str(photos), "--results", str(inside), "--server", server.url]
        assert cm.main(["run", "cpu", *options]) == 1
    assert "can't go in the folder with the photos" in capsys.readouterr().err
    assert snapshot(photos) == before


def test_a_failed_photo_counts_as_no_name(measure, server, photos, results):
    make_image(photos / "a.png", "red")
    make_image(photos / "b.png", "green")
    server.slots = 1
    answers = iter([500, '{"name": "x"}'])
    server.answer = lambda _body: next(answers)
    assert measure("qwen3.5-4b-q4") == 0
    run = cm.load_run(results, "qwen3.5-4b-q4")
    assert run.errors == 2, "one failed, and Dubframe can't use a name of one letter"
    assert run.broken == 0, "a photo isn't counted twice"


def test_a_measurement_is_only_replaced_when_asked(measure, photos, results, capsys):
    make_image(photos / "a.png")
    assert measure("cpu") == 0
    assert measure("cpu") == 1
    assert "--again" in capsys.readouterr().err
    assert measure("cpu", "--again") == 0
    (results / "judging.json").write_text("{}", encoding="utf-8")
    assert measure("cpu", "--again") == 1


def test_only_the_small_check_can_use_fewer_photos(measure, photos, results):
    for number, colour in enumerate(("red", "green", "blue")):
        make_image(photos / f"{number}.png", colour)
    assert measure("cpu", "--limit", "2") == 0
    assert len(cm.load_run(results, "cpu").photos) == 2
    assert measure("qwen3.5-4b-q4", "--limit", "2") == 1


def test_a_stopped_measurement_is_not_saved(measure, server, photos, results, monkeypatch):
    for number, colour in enumerate(("red", "green", "blue")):
        make_image(photos / f"{number}.png", colour)

    def stop(_body):
        monkeypatch.setattr(shutdown, "requested", True)

    server.answer = stop
    assert measure("cpu") == 1
    assert not (results / "run-cpu.json").exists()
    assert not list(results.glob("*.part*"))


def test_a_command_can_start_the_server(photos, results, monkeypatch):
    make_image(photos / "a.png")
    seen = []

    def refuse(options):
        seen.append(options)
        raise cm.EngineError("not today")

    monkeypatch.setattr(cm.cli, "open_engine", refuse)
    command = "llama-server -m model.gguf --mmproj mmproj.gguf"
    folders = ["--photos", str(photos), "--results", str(results)]
    assert cm.main(["run", "cpu", *folders, "--start-server", command]) == 1
    assert seen[0].start_server == command
    assert seen[0].engine == "server"


def test_memory_of_each_card_is_watched(monkeypatch):
    use = iter([(500, 900), (500, 14_000), (700, 6_000)])
    last = [(0, 0)]

    def nvidia_smi(*_a, **_k):
        last[0] = next(use, last[0])
        small, large = last[0]
        text = f"0, NVIDIA GeForce GTX 1070, {small}, 8192\n1, NVIDIA GeForce RTX 3090, {large}, "
        return types.SimpleNamespace(stdout=text + "24576\nnonsense\n")

    monkeypatch.setattr(cm.shutil, "which", lambda name: name)
    monkeypatch.setattr(cm.subprocess, "run", nvidia_smi)
    watch = cm.GpuWatch()
    watch._look()
    small, large = watch.stop()
    assert (small["before_mb"], small["peak_mb"]) == (500, 700)
    assert (large["before_mb"], large["peak_mb"]) == (900, 14_000)
    assert "RTX 3090 13.7 of 24 GB (0.9 before)" in cm.memory(
        cm.Run("x", {"gpu_memory": [small, large]})
    )

    def broken(*_a, **_k):
        raise subprocess.TimeoutExpired("nvidia-smi", 10)

    monkeypatch.setattr(cm.subprocess, "run", broken)
    assert cm.GpuWatch().stop() == []


# ── Choosing and judging ─────────────────────────────────────────────────────

CHALLENGERS = [key for key, entrant in cm.ENTRANTS.items() if entrant.role == "challenger"]


def save_all(results, names):
    save_run(results, TODAY, names)
    for key in CHALLENGERS:
        save_run(results, key, names)


def test_the_two_with_the_least_trouble_go_on(results):
    good = ["a-b", "c-d", "e-f"]
    save_run(results, TODAY, good)
    save_run(results, CHALLENGERS[0], ["", "c-d", "e-f"])
    save_run(results, CHALLENGERS[1], ["a-b", "a-b", "a-b"])
    save_run(results, CHALLENGERS[2], good, seconds=2)
    save_run(results, CHALLENGERS[3], good, broken=(1,))
    save_run(results, "cpu", good, seconds=0.1)
    with pytest.raises(cm.TestError, match=f"measured first: {CHALLENGERS[4]}"):
        cm.Judging(results)
    save_run(results, CHALLENGERS[4], good, seconds=1)
    assert cm.Judging(results).challengers == [CHALLENGERS[4], CHALLENGERS[2]]
    with pytest.raises(cm.TestError, match="can't change"):
        cm.Judging(results, [CHALLENGERS[0]])


def test_a_narrow_lead_is_said(results):
    names = [f"name-{n}" for n in range(10)]
    save_all(results, names)
    save_run(results, CHALLENGERS[2], names, seconds=5, broken=(1, 2, 3))
    save_run(results, CHALLENGERS[3], names, seconds=5, broken=(1, 2, 3, 4))
    text = cm.report(results)
    assert f"narrow lead over {CHALLENGERS[4]}, {CHALLENGERS[2]}. Use" in text


def test_judging_needs_today(results):
    save_run(results, CHALLENGERS[0], ["a-b"])
    with pytest.raises(cm.TestError, match="Measure today first"):
        cm.Judging(results, [CHALLENGERS[0]])
    assert not (results / "judging.json").exists()


def judged(results, choose, names_today, names_other, seconds=(1.0, 1.0)):
    """Judge one challenger with ``choose(today, other)``, which gives better and who is wrong."""
    key = CHALLENGERS[0]
    save_run(results, TODAY, names_today, seconds[0])
    save_run(results, key, names_other, seconds[1])
    judging = cm.Judging(results, [key])
    for number, r in enumerate(judging.to_ask):
        today, other = (r.left, r.right) if r.today_is_left else (r.right, r.left)
        better, wrong = choose(today, other)
        side = "tie" if better == "tie" else ("left" if better == r.left else "right")
        judging.answer(number, side, r.left in wrong, r.right in wrong)
    return cm.score(cm.Judging(results), key)  # read back, as after a restart


def test_answers_count_for_the_right_side(results):
    today = [f"today-{n}" for n in range(40)]
    other = [f"other-{n}" for n in range(40)]

    def choose(old, new):
        number = int(old.split("-")[1])
        if number < 10:
            return old, {new}
        return ("tie", {old, new}) if number < 13 else (new, set())

    s = judged(results, choose, today, other)
    assert (s.rounds, s.wins, s.ties, s.wrong, s.wrong_today) == (40, 27, 3, 13, 3)
    sides = [r.today_is_left for r in cm.Judging(results).rounds]
    assert 5 < sum(sides) < 35, "the sides are mixed"


def test_equal_and_missing_names_are_not_asked(results):
    today = ["same", "", "today", "", "x-y"]
    other = ["same", "other", "", "", "z"]
    s = judged(results, lambda _old, new: (new, set()), today, other)
    assert len(cm.Judging(results).to_ask) == 1
    assert (s.rounds, s.wins, s.ties, s.wrong, s.wrong_today) == (5, 2, 2, 2, 2)


@pytest.mark.parametrize(
    ("wins", "ties", "wrong", "wrong_today", "faster", "verdict"),
    [
        (60, 0, 0, 0, -1, "wins on quality"),
        (50, 20, 2, 2, 0, "wins on quality"),
        (59, 1, 0, 0, 0, "is a draw"),
        (90, 0, 3, 2, 0.9, "loses, because more"),
        (59, 1, 0, 0, 0.25, "wins on speed"),
        (59, 1, 0, 0, 0.24, "is a draw"),
        (41, 0, 0, 0, 0.3, "wins on speed"),
        (40, 0, 0, 0, 0.9, "loses on quality"),
    ],
)
def test_the_rule_from_the_plan(wins, ties, wrong, wrong_today, faster, verdict):
    s = cm.Score("x", 100, wins, ties, wrong, wrong_today, faster)
    assert s.verdict.startswith(verdict)
    assert s.won == verdict.startswith("wins")


def test_the_report_names_the_winner_and_no_photo(results):
    today = [f"secret-party-{n}" for n in range(10)]
    save_all(results, today)
    save_run(results, CHALLENGERS[1], [f"other-{n}" for n in range(10)], seconds=0.5)
    save_run(results, CHALLENGERS[2], [f"third-{n}" for n in range(10)], seconds=3)
    assert "Not judged yet. The best two" in cm.report(results)

    judging = cm.Judging(results, [CHALLENGERS[1], CHALLENGERS[2]])
    assert "20 of 20 pairs to go" in cm.report(results)
    for number, r in enumerate(judging.to_ask):
        other_side = "right" if r.today_is_left else "left"
        judging.answer(number, "tie" if r.challenger == CHALLENGERS[1] else other_side, 0, 0)

    text = cm.report(results)
    assert "It wins on speed, with quality a draw" in text
    assert f"The winner: {cm.ENTRANTS[CHALLENGERS[2]].label}" in text, "quality goes first"
    for private in ("secret", "party", "other-", str(results)):
        assert private not in text


def test_nobody_wins_a_draw(results):
    s = judged(results, lambda *_: ("tie", set()), ["a-b"] * 4, ["c-d"] * 4)
    assert not s.won
    assert "No challenger won" in cm.report(results)


def test_an_answer_cut_short_is_asked_again(results):
    save_run(results, TODAY, ["a-b", "c-d"])
    save_run(results, CHALLENGERS[0], ["e-f", "g-h"])
    judging = cm.Judging(results, [CHALLENGERS[0]])
    judging.answer(0, "tie", False, False)
    with judging.answers_file.open("a", encoding="utf-8") as file:
        file.write('{"round": "00')
    again = cm.Judging(results)
    assert again.left_to_do == 1
    again.answer(1, "left", False, True)
    assert cm.Judging(results).left_to_do == 0


# ── The page ─────────────────────────────────────────────────────────────────


@pytest.fixture
def page(results, photos):
    """The running page, with a function that asks it for something."""
    sideways = make_image(photos / "1.jpg", "red", (80, 40), exif=_exif(), comment="SecretNote")
    make_image(photos / "2.jpg", "green")
    save_run(results, TODAY, ["old-one", "old-two"])
    save_run(results, CHALLENGERS[0], ["new-one", "new-two"])
    judging = cm.Judging(results, [CHALLENGERS[0]])
    server = judging_page.JudgingServer(judging, {"001": sideways, "002": photos / "2.jpg"})
    threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True).start()

    def ask(path, body=None, host=server.host, secret=server.secret):
        connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=10)
        connection.request(
            "GET" if body is None else "POST",
            f"/{secret}/{path}",
            None if body is None else json.dumps(body),
            {"Host": host},
        )
        reply = connection.getresponse()
        data = reply.read()
        connection.close()
        return reply, data

    yield server, ask
    server.shutdown()
    server.server_close()


def _exif():
    exif = Image.Exif()
    exif[0x0112] = 6  # turned a quarter
    exif[0x010F] = "SecretCamera"
    return exif


def test_the_page_stays_blind(page):
    server, ask = page
    reply, html = ask("")
    assert reply.status == 200
    ask("answer", {"number": 0, "better": "tie", "wrong_left": True, "wrong_right": False})
    seen = html + ask("next")[1] + ask("round/0")[1] + ask("round/1")[1]
    for hidden in (b"qwen", b"Qwen", b"today", b"challenger", b"001", b".jpg"):
        assert hidden not in seen
    given = json.loads(ask("next")[1])
    assert {given["left"].split()[0], given["right"].split()[0]} == {"old", "new"}
    assert server.server_address[0] == "127.0.0.1"


def test_only_the_page_itself_is_answered(page):
    server, ask = page
    answer = {"number": 0, "better": "tie", "wrong_left": False, "wrong_right": False}
    for wrong in ({"secret": "guess"}, {"host": "evil.example"}):
        for path, body in (("", None), ("photo/0", None), ("next", None), ("answer", answer)):
            assert ask(path, body, **wrong)[0].status == 404
    assert server.judging.answers == {}


def test_the_photo_is_upright_and_tells_nothing_else(page):
    server, ask = page
    numbers = [n for n, r in enumerate(server.judging.to_ask) if r.photo == "001"]
    reply, data = ask(f"photo/{numbers[0]}")
    assert reply.headers["Cache-Control"] == "no-store"
    assert b"Secret" not in data
    with Image.open(judging_page.io.BytesIO(data)) as shown:
        assert shown.size == (40, 80)
        assert not shown.getexif()


def test_judging_from_start_to_end(page, results):
    server, ask = page
    for bad in (
        {"number": 0, "better": "best", "wrong_left": False, "wrong_right": False},
        {"number": 9, "better": "tie", "wrong_left": False, "wrong_right": False},
        {"number": -1, "better": "tie", "wrong_left": False, "wrong_right": False},
        {"better": "tie"},
        [],
    ):
        assert ask("answer", bad)[0].status == 400
    for number in range(2):
        assert json.loads(ask("next")[1])["number"] == number
        ask("finished", {})
        assert not server.finished
        answer = {"number": number, "better": "left", "wrong_left": False, "wrong_right": True}
        assert ask("answer", answer)[0].status == 200
    assert json.loads(ask("next")[1]) == {"finished": True}
    assert json.loads(ask("round/1")[1])["answer"]["wrong_right"] is True, "can be changed"
    ask("answer", {"number": 1, "better": "tie", "wrong_left": False, "wrong_right": False})
    ask("finished", {})
    assert server.finished
    assert cm.Judging(results).answers[server.judging.to_ask[1].id]["better"] == "tie"


def test_the_whole_test_from_the_command_line(measure, photos, results, monkeypatch, capsys):
    monkeypatch.setattr(torch.cuda, "available", True)
    make_image(photos / "a.png", "red")
    make_image(photos / "b.png", "green")
    before = snapshot(photos)
    for entrant in (TODAY, *CHALLENGERS, "small-gpu", "cpu"):
        assert measure(entrant) == 0
        # Two tiny photos take so little time that one model can seem 25% faster by chance.
        run = cm.load_run(results, entrant).data
        cm.write_json(results / f"run-{entrant}.json", {**run, "seconds_per_photo": 1.0})
    # The stand-in models all say the same, so there is nothing to ask.
    assert cm.main(["judge", "--results", str(results), "--no-browser"]) == 0
    assert "No challenger won" in capsys.readouterr().out
    assert cm.main(["report", "--results", str(results)]) == 0
    assert snapshot(photos) == before


def test_the_fallback_name_is_still_the_same():
    assert cm.validate_caption("") == cm.NO_NAME
