"""The page on which names are judged. Only this computer can open it, and nothing leaves it."""

from __future__ import annotations

import io
import json
import re
import secrets
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock, Thread

from PIL import Image, ImageOps

from dubframe import shutdown

MOST_PIXELS_WIDE = 1800

PAGE = r"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Which name is better?</title>
<style>
  :root { color-scheme: dark; --bg: #15161a; --card: #22242b; --line: #3a3d47; --text: #f1f1f4;
          --quiet: #a9acb8; --pick: #7aa2ff; --wrong: #ff8f87; }
  * { box-sizing: border-box; }
  body { margin: 0; height: 100vh; display: grid; grid-template-rows: auto 1fr auto auto;
         gap: 14px; padding: 16px 24px; background: var(--bg); color: var(--text);
         font: 17px/1.4 system-ui, sans-serif; }
  header { display: flex; justify-content: space-between; color: var(--quiet); }
  #photo { min-height: 0; display: grid; place-items: center; }
  img { max-width: 100%; max-height: 100%; min-height: 0; object-fit: contain; }
  #names { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
  button { font: inherit; color: inherit; background: var(--card); border: 1px solid var(--line);
           border-radius: 8px; padding: 10px 14px; cursor: pointer; }
  button:hover { border-color: var(--pick); }
  button:focus-visible { outline: 3px solid var(--pick); outline-offset: 2px; }
  .name { width: 100%; min-height: 84px; font-size: 22px; }
  .side { display: grid; gap: 8px; }
  .wrong[aria-pressed=true] { border-color: var(--wrong); color: var(--wrong); }
  .chosen { border: 2px solid var(--pick); }
  footer { display: flex; justify-content: center; gap: 14px; }
  kbd { color: var(--quiet); font: inherit; font-size: 14px; }
  #end { place-self: center; font-size: 22px; text-align: center; }
  [hidden] { display: none !important; }
</style>
<header>
  <span>Which name fits this photo better?</span><span id="count" role="status"></span>
</header>
<main id="photo"><img id="image" alt="The photo to name"></main>
<div id="names">
  <div class="side">
    <button class="name" id="left"></button>
    <button class="wrong" id="wrong_left" aria-pressed="false">Plain wrong <kbd>1</kbd></button>
  </div>
  <div class="side">
    <button class="name" id="right"></button>
    <button class="wrong" id="wrong_right" aria-pressed="false">Plain wrong <kbd>2</kbd></button>
  </div>
</div>
<footer>
  <button id="back">Go back <kbd>Backspace</kbd></button>
  <button id="tie">Equally good <kbd>&darr;</kbd></button>
  <span><kbd>&larr; and &rarr; choose a side</kbd></span>
</footer>
<div id="end" hidden></div>
<script>
const $ = id => document.getElementById(id);
let now = null, busy = false;
const post = (page, body) => fetch(page, {method: "POST",
  headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)});

async function show(number) {
  const reply = await fetch(number === undefined ? "next" : "round/" + number);
  if (!reply.ok) throw new Error(reply.status);
  now = await reply.json();
  if (now.finished) return finish();
  $("image").src = "photo/" + now.number;
  $("count").textContent = `${now.number + 1} of ${now.total}, ${now.left_to_do} to go`;
  for (const side of ["left", "right"]) {
    $(side).textContent = now[side];
    $(side).classList.toggle("chosen", now.answer?.better === side);
    press("wrong_" + side, !!now.answer?.["wrong_" + side]);
  }
  $("tie").classList.toggle("chosen", now.answer?.better === "tie");
  $("back").disabled = now.number === 0;
  if (document.activeElement !== document.body) document.activeElement.blur();
}
function press(id, on) { $(id).setAttribute("aria-pressed", on); }
function flip(id) { press(id, $(id).getAttribute("aria-pressed") !== "true"); }
async function step(work) {
  if (busy || !now || now.finished) return;
  busy = true;
  try { await work(); }
  catch { $("count").textContent = "The program has stopped. Your answers up to here are saved."; }
  finally { busy = false; }
}
const choose = better => step(async () => {
  const reply = await post("answer", {number: now.number, better,
    wrong_left: $("wrong_left").getAttribute("aria-pressed") === "true",
    wrong_right: $("wrong_right").getAttribute("aria-pressed") === "true"});
  if (!reply.ok) throw new Error(reply.status);
  await show();
});
const back = () => step(() => now.number > 0 ? show(now.number - 1) : null);
function finish() {
  for (const id of ["photo", "names"]) $(id).hidden = true;
  document.querySelector("footer").hidden = true;
  $("count").textContent = "";
  $("end").hidden = false;
  $("end").textContent =
    "That was the last one. The outcome is in the terminal, and you can close this page.";
  post("finished", {});
}
$("left").onclick = () => choose("left");
$("right").onclick = () => choose("right");
$("tie").onclick = () => choose("tie");
$("back").onclick = back;
$("wrong_left").onclick = () => flip("wrong_left");
$("wrong_right").onclick = () => flip("wrong_right");
addEventListener("keydown", event => {
  if (event.repeat || event.ctrlKey || event.altKey || event.metaKey) return;
  if (!now || now.finished) return;
  const act = {ArrowLeft: () => choose("left"), ArrowRight: () => choose("right"),
    ArrowDown: () => choose("tie"), Backspace: back,
    1: () => flip("wrong_left"), 2: () => flip("wrong_right")}[event.key];
  if (act) { event.preventDefault(); act(); }
});
show().catch(() => { $("count").textContent = "The page couldn't load. Is the program running?"; });
</script>
</html>
"""


class JudgingServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, judging, photos: dict[str, Path]):
        super().__init__(("127.0.0.1", 0), Handler)
        self.judging = judging
        self.photos = photos
        self.lock = Lock()
        self.finished = False
        # Other pages and programs can reach this port too, but they can't guess this.
        self.secret = secrets.token_urlsafe(24)
        self.host = f"127.0.0.1:{self.server_port}"
        self.address = f"http://{self.host}/{self.secret}/"

    def round(self, number: int) -> dict:
        """What the page may know: the names, but never whose they are."""
        asked = self.judging.to_ask[number]
        given = self.judging.answers.get(asked.id)
        return {
            "number": number,
            "total": len(self.judging.to_ask),
            "left_to_do": self.judging.left_to_do,
            "left": asked.left.replace("-", " "),
            "right": asked.right.replace("-", " "),
            "answer": given
            and {key: given[key] for key in ("better", "wrong_left", "wrong_right")},
        }

    def next_round(self) -> dict:
        for number, asked in enumerate(self.judging.to_ask):
            if asked.id not in self.judging.answers:
                return self.round(number)
        return {"finished": True}

    def picture(self, number: int) -> bytes:
        """The photo the right way up, without what the file says about place and time."""
        with Image.open(self.photos[self.judging.to_ask[number].photo]) as image:
            shown = ImageOps.exif_transpose(image).convert("RGB")
        shown.thumbnail((MOST_PIXELS_WIDE, MOST_PIXELS_WIDE))
        packed = io.BytesIO()
        Image.frombytes("RGB", shown.size, shown.tobytes()).save(packed, "JPEG", quality=92)
        return packed.getvalue()


class Handler(BaseHTTPRequestHandler):
    server: JudgingServer

    def log_message(self, *_args) -> None:
        pass

    def _page(self) -> str | None:
        """What is asked for, or None when the request isn't from the page itself."""
        start = f"/{self.server.secret}/"
        if self.headers.get("Host") != self.server.host or not self.path.startswith(start):
            return None
        return self.path.removeprefix(start)

    def do_GET(self) -> None:  # noqa: N802
        page = self._page()
        if page == "":
            return self._send(PAGE.encode("utf-8"), "text/html; charset=utf-8")
        if page == "next":
            with self.server.lock:
                return self._send_json(self.server.next_round())
        found = re.fullmatch(r"(round|photo)/(\d{1,6})", page or "")
        if not found or int(found[2]) >= len(self.server.judging.to_ask):
            return self._send(b"", "text/plain", 404)
        if found[1] == "photo":
            return self._send(self.server.picture(int(found[2])), "image/jpeg")
        with self.server.lock:
            return self._send_json(self.server.round(int(found[2])))

    def do_POST(self) -> None:  # noqa: N802
        page = self._page()
        if page == "finished":
            with self.server.lock:
                self.server.finished = self.server.judging.left_to_do == 0
            return self._send_json({})
        if page != "answer":
            return self._send(b"", "text/plain", 404)
        try:
            length = min(int(self.headers.get("Content-Length", 0)), 10_000)
            given = json.loads(self.rfile.read(length))
            with self.server.lock:
                if not 0 <= given["number"] < len(self.server.judging.to_ask):
                    raise ValueError("no such round")
                self.server.judging.answer(**given)
        except (ValueError, TypeError, KeyError):
            return self._send(b"", "text/plain", 400)
        return self._send_json({})

    def _send_json(self, content: dict) -> None:
        self._send(json.dumps(content).encode("utf-8"), "application/json")

    def _send(self, data: bytes, kind: str, status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")  # no photo stays behind in the browser
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'none'; img-src 'self'; connect-src 'self'; "
            "style-src 'unsafe-inline'; script-src 'unsafe-inline'; frame-ancestors 'none'",
        )
        self.end_headers()
        self.wfile.write(data)


def serve(judging, photos: dict[str, Path], *, open_browser: bool) -> None:
    """Show the page until every pair is judged, or until Ctrl+C. Answers are saved at once."""
    if not judging.left_to_do:
        return
    server = JudgingServer(judging, photos)
    worker = Thread(target=server.serve_forever, args=(0.1,), daemon=True)
    worker.start()
    print(f"{judging.left_to_do} pairs to judge. Open this page: {server.address}")
    print("Every answer is saved at once, so you can stop with Ctrl+C and go on later.", flush=True)
    if open_browser:
        webbrowser.open(server.address)
    try:
        while not server.finished and not shutdown.requested:
            worker.join(0.1)
    finally:
        server.shutdown()
        server.server_close()
