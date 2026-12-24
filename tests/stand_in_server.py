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
        self.reset()
        self._http = ThreadingHTTPServer(("127.0.0.1", port), self._handler())
        self._http.daemon_threads = True
        self.port = self._http.server_port
        self.url = f"http://127.0.0.1:{self.port}"
        threading.Thread(target=self._http.serve_forever, args=(0.02,), daemon=True).start()

    def reset(self):
        self.model_path = DEFAULT_MODEL
        self.model_size = 9_000_000_000
        # Names of models, for a llama.cpp that holds several and loads the one a request names.
        self.offers = []
        self.key = None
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
        self.lock = threading.Lock()

    def close(self):
        self._http.shutdown()
        self._http.server_close()

    # ── What the real servers do ─────────────────────────────────────────────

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
        if body.get("model") and not self.offers:
            self.model_path = f"/models/{body['model']}"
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
                if page == "/props" and server.offers and not named:
                    return self.reply({"role": "router", "model_path": "none"})
                if page == "/props" and server.offers and not self.is_offered(named):
                    return None
                if page == "/props" and server.has_props:
                    return self.reply(
                        {
                            "model_path": server.model_path,
                            "total_slots": server.slots,
                            "modalities": {"vision": server.vision},
                        }
                    )
                if page == "/v1/models":
                    if server.offers:
                        models = [
                            {
                                "id": name,
                                "status": {
                                    "value": "loaded" if name in server.model_path else "unloaded"
                                },
                            }
                            for name in server.offers
                        ]
                        return self.reply({"object": "list", "data": models})
                    model = {"id": server.model_path}
                    if server.kind == "llama.cpp":
                        model["meta"] = {"size": server.model_size}
                    return self.reply({"object": "list", "data": [model]})
                return self.error(404, "File Not Found")

            def do_POST(self):  # noqa: N802
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if server.dead:
                    self.close_connection = True
                    return None
                if not self.allowed():
                    return None
                assert self.path == "/v1/chat/completions"
                if server.offers and not self.is_offered(body.get("model")):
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
                    content, reason = None, "stop"
                    if server.answer and not is_test:
                        content = server.answer(body)
                        if isinstance(content, int):
                            return self.error(content, "it went wrong")
                        if isinstance(content, tuple):
                            content, reason = content
                    if content is None:
                        content = server.chat(body)
                    message = {"role": "assistant", "content": content}
                    return self.reply(
                        {
                            "model": server.model_path,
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
                if server.key and self.headers.get("Authorization") != f"Bearer {server.key}":
                    self.error(401, "Invalid API key")
                    return False
                return True

            def error(self, status, message):
                # FastAPI, under TabbyAPI, says "detail". llama.cpp follows OpenAI.
                wrapped = (
                    {"detail": message}
                    if server.kind == "tabbyapi"
                    else {"error": {"code": status, "message": message}}
                )
                return self.reply(wrapped, status)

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
