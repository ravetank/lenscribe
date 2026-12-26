"""A stand-in for TabbyAPI and llama.cpp, written from their source code in December 2026.

It answers as they do, including where they differ: how each finds the JSON rule in a request,
which pages need a key, and what an error looks like. It looks at the picture it is sent, so a
test can tell which photo a caption came from. It says nothing about how well a real model names
photos, or how fast.
"""

import base64
import io
import json
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs

import transformers  # the stand-in in tests/stubs, for its list of captions
from PIL import Image

DEFAULT_MODEL = "/models/Stand-In-9B-Q8_0.gguf"


class StandInServer:
    def __init__(self, kind="llama.cpp", port=0):
        self.kind = kind
        self.lock = threading.Lock()
        self.reset()
        self._http = ThreadingHTTPServer(("127.0.0.1", port), self._handler())
        self._http.daemon_threads = True
        self.port = self._http.server_port
        self.url = f"http://127.0.0.1:{self.port}"
        threading.Thread(target=self._http.serve_forever, args=(0.02,), daemon=True).start()

    def reset(self):
        self.model_path = DEFAULT_MODEL  # the loaded one. None is a TabbyAPI without one
        self.model_size = 9_000_000_000
        # Names of the models there are, when there are several. llama.cpp then loads the one that
        # a request names. TabbyAPI lists them by where they are in its folder, /models.
        self.offers = []
        self.blind = []  # those that can't see photos
        self.key = None
        self.admin_key = None  # only TabbyAPI has this second key
        self.served_name = None  # a name its owner gave the model, in TabbyAPI
        self.load_problem = None  # why TabbyAPI can't load a model
        self.load_seconds = 0.0
        self.loads = []  # the names TabbyAPI was asked to load
        self.vision = True
        self.slots = 4
        self.loading = 0  # how many times /health says it is still loading
        self.follows_rule = True
        self.answer = None  # a function of the request, for answers that aren't captions
        self.seconds = 0.0  # how long each caption takes
        self.has_props = True
        self.dead = False  # hang up on everyone, as a crashing server does
        self.requests = []
        self.sizes = []
        self.busy = self.most_busy = 0
        self.connections = set()  # those of this test, without any that an earlier one left

    def wait_until_idle(self):
        """Until it is done with requests that Dubframe gave up on, which a test may count."""
        time.sleep(0.05)
        while self.connections:
            time.sleep(0.01)

    def close(self):
        self._http.shutdown()
        self._http.server_close()

    # ── What the real servers do ─────────────────────────────────────────────

    @property
    def is_tabby(self):
        return self.kind == "tabbyapi"

    @property
    def is_router(self):
        """A llama.cpp that holds several models. "other" is a server that only OpenAI's way."""
        return self.kind == "llama.cpp" and bool(self.offers)

    def answers_as(self, body):
        """The model in a reply. It is the one that answered, and not what the request said."""
        if self.is_tabby:
            return self.served_name or self.model_path.rpartition("/")[2]
        if self.is_router or (self.kind == "other" and self.offers):
            return body["model"]
        return re.split(r"[/\\]", self.model_path)[-1]

    def can_see(self, name):
        return self.vision and name not in self.blind

    def cards(self, key_is_admin):
        if self.is_router:
            return [
                {
                    "id": name,
                    "owned_by": "llamacpp",
                    "status": {"value": "loaded" if name in self.model_path else "unloaded"},
                    "architecture": {
                        "input_modalities": ["text", "image"] if self.can_see(name) else ["text"]
                    },
                }
                for name in self.offers
            ]
        if self.is_tabby:
            loaded = (self.model_path or "").removeprefix("/models/")
            names = [*self.offers] if key_is_admin else []
            if loaded and loaded not in names:
                names.append(loaded)
            return [
                {
                    "id": (not key_is_admin and self.served_name) or name,
                    "owned_by": "tabbyAPI",
                    "meta": {"size": self.model_size if name == loaded else None},
                }
                for name in names
            ]
        if self.kind == "other" or not self.has_props:
            return [{"id": name} for name in self.offers or [self.model_path]]
        name = re.split(r"[/\\]", self.model_path)[-1]
        return [{"id": name, "owned_by": "llamacpp", "meta": {"size": self.model_size}}]

    def loading_report(self, name):
        """What TabbyAPI sends while it loads. It says 200 first, so a failure comes in the text."""

        def line(content):
            return f"data: {json.dumps(content)}\r\n\r\n"

        if self.model_path == f"/models/{name}":
            return line({"model_type": "model", "module": 1, "modules": 1, "status": "finished"})
        self.model_path = None  # it unloads the old one first
        if self.load_problem:
            return line({"error": {"message": self.load_problem, "trace": "..."}})
        self.model_path = f"/models/{name}"
        return "".join(
            line({"model_type": "model", "module": n, "modules": 2, "status": status})
            for n, status in ((1, "processing"), (2, "processing"), (2, "finished"))
        )

    def schema_of(self, body):
        """Where each server looks for the JSON rule. Anything else is ignored in silence."""
        wanted = body.get("response_format") or {}
        if not self.follows_rule or wanted.get("type") != "json_schema":
            return None
        wrapper = wanted.get("json_schema") or {}
        if self.kind == "tabbyapi" and not ("name" in wrapper and "schema" in wrapper):
            return wrapper or None
        return wrapper.get("schema")

    def chat(self, body):
        picture, question = body["messages"][0]["content"]
        data = re.fullmatch(r"data:image/\w+;base64,(.*)", picture["image_url"]["url"]).group(1)
        with Image.open(io.BytesIO(base64.b64decode(data))) as image:
            assert image.format == "JPEG"
            self.sizes.append(image.size)
            colour = transformers._colour_name(image.convert("RGB"))
        schema = self.schema_of(body)
        if schema is None:
            return f"This is a lovely {colour} picture."
        ((field, rule),) = schema["properties"].items()
        if "enum" in rule:
            return json.dumps({field: colour if colour in rule["enum"] else rule["enum"][0]})
        caption = f"plain {colour} square"
        transformers.calls.append(caption)
        if transformers.on_generate is not None:
            transformers.on_generate(len(transformers.calls))
        return json.dumps({field: caption})

    def _handler(server):  # noqa: N805
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass

            def setup(self):
                self.of_this_test = server.connections
                with server.lock:
                    self.of_this_test.add(self)
                super().setup()

            def finish(self):
                try:
                    super().finish()
                finally:
                    with server.lock:
                        self.of_this_test.discard(self)

            def do_GET(self):  # noqa: N802
                page = self.path.partition("?")[0]
                if page == "/health":
                    with server.lock:
                        server.loading -= 1
                        loading = server.loading >= 0
                    return self.error(503, "Loading model") if loading else self.reply({})
                if not self.allowed():
                    return None
                named = parse_qs(self.path.partition("?")[2]).get("model", [""])[0]
                if page == "/props" and server.has_props and server.kind != "other":
                    if server.is_router and not named:
                        return self.reply({"role": "router", "model_path": "none"})
                    if server.is_router and not self.is_offered(named):
                        return None
                    if server.model_path is None:
                        return self.error(503, "No models are currently loaded.")
                    loaded = named or server.model_path.removeprefix("/models/")
                    return self.reply(
                        {
                            "model_path": server.model_path,
                            "total_slots": server.slots,
                            "modalities": {"vision": server.can_see(loaded)},
                        }
                    )
                if page == "/v1/models":
                    cards = server.cards(self.is_admin())
                    return self.reply({"object": "list", "data": cards})
                if page == "/v1/auth/permission" and server.is_tabby:
                    return self.reply({"permission": "admin" if self.is_admin() else "api"})
                return self.error(404, "File Not Found")

            def do_POST(self):  # noqa: N802
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if server.dead:
                    self.close_connection = True
                    return None
                if not self.allowed():
                    return None
                if self.path == "/v1/model/load" and server.is_tabby:
                    if not self.is_admin():
                        return self.error(401, "Invalid admin key")
                    if body["model_name"] not in server.offers:
                        return self.error(404, "Could not find the model path for load.")
                    return self.stream(body["model_name"])
                assert self.path == "/v1/chat/completions"
                if server.is_tabby:
                    assert "model" not in body, "it can be set to load what a request names"
                    if server.model_path is None:
                        return self.error(503, "No models are currently loaded.")
                elif server.offers and not self.is_offered(body.get("model")):
                    return None
                with server.lock:
                    server.requests.append((dict(self.headers), body))
                    server.busy += 1
                    server.most_busy = max(server.most_busy, server.busy)
                try:
                    is_test = "enum" in json.dumps(body)
                    if not server.vision:
                        return self.error(500, "image input is not supported")
                    if not is_test:
                        time.sleep(server.seconds)
                        if self.of_this_test is not server.connections:
                            return None
                    content, reason = None, "stop"
                    if server.answer and not is_test:
                        content = server.answer(body)
                        if isinstance(content, int):
                            return self.error(content, "it went wrong")
                        if isinstance(content, tuple):
                            content, reason = content
                    answers_as = server.answers_as(body)
                    if content is None:
                        content = server.chat(body)
                    message = {"role": "assistant", "content": content}
                    return self.reply(
                        {
                            "model": answers_as,
                            "choices": [{"message": message, "finish_reason": reason}],
                        }
                    )
                finally:
                    with server.lock:
                        server.busy -= 1

            def is_offered(self, name):
                if name in server.offers:
                    server.model_path = f"/models/{name}/{name}.gguf"
                    return True
                self.error(400, f"model '{name}' not found" if name else "model name is missing")
                return False

            def allowed(self):
                keys = {f"Bearer {key}" for key in (server.key, server.admin_key) if key}
                if keys and self.headers.get("Authorization") not in keys:
                    self.error(401, "Invalid API key")
                    return False
                return True

            def is_admin(self):
                """Without any key, TabbyAPI lets everyone do everything."""
                if not (server.key or server.admin_key):
                    return True
                return self.headers.get("Authorization") == f"Bearer {server.admin_key}"

            def error(self, status, message):
                # FastAPI, under TabbyAPI, says "detail". llama.cpp follows OpenAI.
                wrapped = (
                    {"detail": message}
                    if server.kind == "tabbyapi"
                    else {"error": {"code": status, "message": message}}
                )
                return self.reply(wrapped, status)

            def stream(self, name):
                """TabbyAPI answers at once, and then reports for as long as the loading takes."""
                server.loads.append(name)
                try:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    self.wfile.flush()
                    time.sleep(server.load_seconds)
                    if self.of_this_test is server.connections:
                        self.wfile.write(server.loading_report(name).encode())
                except OSError:
                    pass  # Dubframe hung up
                self.close_connection = True

            def reply(self, content, status=200):
                data = json.dumps(content).encode()
                try:
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                except OSError:
                    pass  # Dubframe hung up, which stopping a run does

        return Handler


if __name__ == "__main__":
    # Run as a program, for the tests that have Dubframe start a server.
    import sys

    running = StandInServer(port=int(sys.argv[1]))
    running.loading = 3
    if "--fail" in sys.argv:
        print("loading the model\nout of memory", flush=True)
        sys.exit(3)
    print("ready", flush=True)
    threading.Event().wait()
