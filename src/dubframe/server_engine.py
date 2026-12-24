"""Get captions from a model server on this computer, such as TabbyAPI or llama.cpp.

Both speak the OpenAI chat format, so only the address differs. The server is told to answer in
JSON of a fixed shape. Some servers and settings ignore that rule without a word, so it is tried
on a small test picture before the first photo.
"""

from __future__ import annotations

import base64
import http.client
import io
import ipaddress
import json
import logging
import os
import re
import selectors
import socket
import threading
import time
from urllib.parse import quote, urlsplit

from PIL import Image

from . import shutdown
from .engine import (
    DEFAULT_MODEL,
    EngineError,
    PhotoError,
    is_default_model,
    strip_thinking_tokens,
)
from .server_process import ServerProcess

log = logging.getLogger(__name__)

DEFAULT_SERVER = "http://127.0.0.1:8080"
KEY_VARIABLE = "DUBFRAME_API_KEY"

CONNECT_SECONDS = 5
REPLY_SECONDS = 600  # a large photo on a processor alone can take minutes
START_SECONDS = 900  # so can reading a large model from a hard disk
RETRY_AFTER = (0.5, 2, 5)  # seconds between tries once a connection breaks
MOST_FAILURES_IN_A_ROW = 5
MOST_AT_ONCE = 4

NAME_SHAPE = {
    "type": "object",
    "properties": {"name": {"type": "string"}},
    "required": ["name"],
    "additionalProperties": False,
}
ASK_FOR_JSON = 'Answer in JSON with one field, "name".'

# The question says nothing about JSON or these words, so only a server that enforces the rule
# answers with one of them in the right shape.
TEST_COLOURS = ("red", "green", "blue", "yellow")
TEST_QUESTION = "Describe this picture in one long sentence."
TEST_SHAPE = {
    "type": "object",
    "properties": {"main_colour": {"type": "string", "enum": list(TEST_COLOURS)}},
    "required": ["main_colour"],
    "additionalProperties": False,
}


class ServerGone(Exception):
    """The connection broke, or there was none."""


class Refused(Exception):
    """The server answered with an error."""

    def __init__(self, status: int, message: str):
        super().__init__(f"error {status}: {message}")
        self.status = status


class Stopped(Exception):
    """The user asked to stop."""


class Address:
    """Where the server is. Refuses to send photos off this computer unless that was allowed."""

    def __init__(self, url: str, *, allow_remote: bool):
        parts = urlsplit(url if "://" in url else f"http://{url}")
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise EngineError(f"{url} isn't a server address. Write it like {DEFAULT_SERVER}")
        if parts.username or parts.password or parts.query or parts.fragment:
            raise EngineError(
                "The server address holds more than an address. "
                f"A key goes in the environment variable {KEY_VARIABLE}"
            )
        try:
            self.port = parts.port or (443 if parts.scheme == "https" else 80)
        except ValueError as exc:
            raise EngineError(f"{url} has a port that isn't a number up to 65535") from exc
        self.host = parts.hostname
        self.secure = parts.scheme == "https"
        self.path = re.sub(r"(/v1)?/*$", "", parts.path)
        self.shown = f"{parts.scheme}://{parts.netloc}{self.path}"
        if not self.is_this_computer() and not allow_remote:
            raise EngineError(
                f"{self.shown} isn't on this computer, so your photos would leave it. "
                "Add --allow-remote-server if you want that"
            )

    def is_this_computer(self) -> bool:
        if self.host == "localhost":
            return True
        try:
            return ipaddress.ip_address(self.host).is_loopback
        except ValueError:
            return False

    def connect(self, seconds: float) -> http.client.HTTPConnection:
        # "localhost" is never looked up, so nothing can point it elsewhere. Windows also waits two
        # seconds on ::1 first, for every connection, when the server only listens on 127.0.0.1.
        hosts = ("127.0.0.1", "::1") if self.host == "localhost" else (self.host,)
        kind = http.client.HTTPSConnection if self.secure else http.client.HTTPConnection
        for host in hosts:
            connection = kind(host, self.port, timeout=CONNECT_SECONDS)
            try:
                connection.connect()
            except OSError as exc:
                connection.close()
                problem = exc
            else:
                connection.sock.settimeout(seconds)
                return connection
        raise ServerGone(str(problem))


class ServerEngine:
    def __init__(
        self,
        address: str,
        *,
        prompt: str,
        model: str | None = None,
        max_pixels: int,
        max_new_tokens: int,
        at_once: int | None = None,
        allow_remote: bool = False,
        start_command: str | None = None,
    ):
        self.address = Address(address, allow_remote=allow_remote)
        self.key = os.environ.get(KEY_VARIABLE, "").strip()
        self.asked_model = model
        self.prompt = f"{prompt} {ASK_FOR_JSON}"
        self.max_pixels = max_pixels
        self.max_new_tokens = max_new_tokens
        self._lock = threading.Lock()
        self._open: set[http.client.HTTPConnection] = set()
        self._stopping = False
        self._failures = 0
        self._process: ServerProcess | None = None
        try:
            self._start(start_command)
            self._check(at_once)
        except Stopped:
            self.close()
            raise EngineError("Stopped before the server was ready") from None
        except BaseException:
            self.close()
            raise

    # ── Before the first photo ───────────────────────────────────────────────

    def _start(self, command: str | None) -> None:
        """Wait until the server answers, and start one first if there is none."""
        up = self._health()
        if up is None:
            if not command:
                raise EngineError(
                    f"No model server answers at {self.address.shown}. Start TabbyAPI or llama.cpp "
                    "with a vision model, or give its address with --server"
                )
            if not self.address.is_this_computer():
                raise EngineError("--start-server only starts a server on this computer")
            self._process = ServerProcess(command)
        waited = time.monotonic()
        said = 0.0
        while not up:
            if self._process and self._process.ended():
                raise EngineError(self._process.why_it_ended())
            if time.monotonic() - waited > START_SECONDS:
                raise EngineError(f"{self.address.shown} still wasn't ready after 15 minutes")
            if time.monotonic() - said > 15:
                log.warning("Waiting until the server at %s is ready", self.address.shown)
                said = time.monotonic()
            self._sleep(0.5)
            up = self._health()

    def _health(self) -> bool | None:
        """Whether the server is ready. None means that nothing answers."""
        try:
            self._send("GET", "/health", seconds=CONNECT_SECONDS)
        except ServerGone:
            return None
        except TimeoutError:
            return False
        except Refused as exc:
            # llama.cpp says 503 while it loads. A server without this page is up all the same.
            return exc.status != 503
        return True

    def _check(self, at_once: int | None) -> None:
        named = bool(self.asked_model)
        about = self._about()
        if about.get("role") == "router" and not named:
            self.asked_model = self._default_on_offer()
            about = self._about()
        if about.get("modalities", {}).get("vision") is False:
            raise EngineError(
                f"The model at {self.address.shown} was loaded without vision, so it can't see "
                "photos. In TabbyAPI, set vision: true. In llama.cpp, add the model's --mmproj file"
            )
        started = time.monotonic()
        reply = self._ask_test_question()
        self.test_seconds = time.monotonic() - started

        about = self._about()  # again, because asking for a model by name can load another one
        path = str(about.get("model_path") or reply.get("model") or "unknown")
        self.model = re.split(r"[/\\]", path.rstrip("/\\"))[-1]
        known_as = {str(n).removesuffix(".gguf") for n in (path, self.model, reply.get("model"))}
        if named and self.asked_model.removesuffix(".gguf") not in known_as:
            log.warning(
                "You asked for %s, but the server is using %s", self.asked_model, self.model
            )
        self.is_default = is_default_model(self.model)
        if not named and not self.is_default:
            log.warning(
                "No model was named, so this run uses the one the server has loaded: %s. "
                "Dubframe's default is %s. Load that in the server to use it",
                self.model,
                DEFAULT_MODEL,
            )
        slots = about.get("total_slots")
        slots = slots if isinstance(slots, int) and slots > 0 else 1
        self.at_once = at_once or min(slots, MOST_AT_ONCE)
        self.settings = {
            "engine": "server",
            "model": self.model,
            "model_size": self._model_size(),
            "prompt": self.prompt,
            "shape": NAME_SHAPE,
            "max_pixels": self.max_pixels,
            "max_new_tokens": self.max_new_tokens,
        }

    def _about(self) -> dict:
        """What the server says about its model. TabbyAPI and llama.cpp both have this page."""
        page = "/props" + (f"?model={quote(self.asked_model, safe='')}" if self.asked_model else "")
        try:
            about = self._send("GET", page, seconds=30)
        except Refused as exc:
            if exc.status in (401, 403):
                raise EngineError(self._key_problem()) from exc
            log.info("The server says nothing about its model (%s)", exc)
            return {}
        except TimeoutError:
            return {}
        except ServerGone as exc:
            raise self._gone(exc) from exc
        return about if isinstance(about, dict) else {}

    def _default_on_offer(self) -> str:
        """The default model's name on a llama.cpp that holds several and loads the one asked for.

        Such a server refuses a request that names no model.
        """
        try:
            offered = [
                (str(model["id"]), (model.get("status") or {}).get("value") == "loaded")
                for model in self._send("GET", "/v1/models", seconds=30)["data"]
            ]
        except Refused as exc:
            if exc.status in (401, 403):
                raise EngineError(self._key_problem()) from exc
            raise EngineError(f"The server wouldn't list its models ({exc})") from exc
        except (ServerGone, TimeoutError) as exc:
            raise self._gone(exc) from exc
        except (KeyError, TypeError, AttributeError) as exc:
            raise EngineError("The server's list of models can't be read") from exc
        ours = [(name, loaded) for name, loaded in offered if is_default_model(name)]
        if not ours:
            names = ", ".join(name for name, _ in offered) or "none"
            raise EngineError(
                f"The server at {self.address.shown} holds several models, but not Dubframe's "
                f"default, {DEFAULT_MODEL}. Name one with --model. It has: {names}"
            )
        # One that is loaded already saves the wait.
        return next((name for name, loaded in ours if loaded), ours[0][0])

    def _model_size(self) -> int | None:
        """Tells two files with one name apart. Only llama.cpp says it."""
        try:
            models = self._send("GET", "/v1/models", seconds=30)
            (only,) = models["data"]
            return only["meta"]["size"]
        except (Refused, ServerGone, TimeoutError, KeyError, TypeError, ValueError):
            return None

    def _ask_test_question(self) -> dict:
        picture = self.prepare(Image.new("RGB", (256, 256), (0, 200, 0)))
        try:
            reply = self._chat(picture, TEST_QUESTION, TEST_SHAPE, 64)
        except Refused as exc:
            if exc.status in (401, 403):
                raise EngineError(self._key_problem()) from exc
            raise EngineError(
                f"The server at {self.address.shown} couldn't handle a test picture ({exc})"
            ) from exc
        except (ServerGone, TimeoutError) as exc:
            raise self._gone(exc) from exc
        try:
            self.test_colour = json.loads(said(reply))["main_colour"]
            followed = self.test_colour in TEST_COLOURS
        except (ValueError, KeyError, TypeError):
            followed = False
        if not followed:
            raise EngineError(
                f"The server at {self.address.shown} ignores the rule to answer in JSON, so its "
                f"names can't be relied on. It answered {said(reply)[:80]!r}. Update the server, "
                "or check that thinking is off for this model"
            )
        if self.test_colour != "green":
            log.warning(
                "The model called a plain green test picture %s, so it may not see your photos "
                "well. Look the names over before you apply them",
                self.test_colour,
            )
        return reply

    # ── One photo ────────────────────────────────────────────────────────────

    def prepare(self, image: Image.Image) -> str:
        """Shrink a photo to the largest size wanted, and pack it for sending."""
        pixels = image.width * image.height
        if pixels > self.max_pixels:
            scale = (self.max_pixels / pixels) ** 0.5
            size = (max(1, int(image.width * scale)), max(1, int(image.height * scale)))
            image = image.resize(size, Image.Resampling.LANCZOS)
        packed = io.BytesIO()
        # No colour is thrown away, because that blurs small coloured text.
        image.save(packed, "JPEG", quality=95, subsampling=0)
        return base64.b64encode(packed.getvalue()).decode("ascii")

    def caption(self, prepared: str) -> str:
        try:
            name = self._name_from(prepared)
        except PhotoError as exc:
            with self._lock:
                self._failures += 1
                if self._failures >= MOST_FAILURES_IN_A_ROW:
                    raise EngineError(
                        f"The server failed on {self._failures} photos in a row. "
                        f"The last time, {exc}"
                    ) from exc
            raise
        with self._lock:
            self._failures = 0
        return name

    def _name_from(self, prepared: str) -> str:
        try:
            reply = self._chat(prepared, self.prompt, NAME_SHAPE, self.max_new_tokens)
        except Refused as exc:
            if exc.status in (401, 403):
                raise EngineError(self._key_problem()) from exc
            raise PhotoError(f"the server gave {exc}") from exc
        except TimeoutError as exc:
            raise PhotoError(f"the server took over {REPLY_SECONDS // 60} minutes") from exc
        except ServerGone as exc:
            raise self._gone(exc) from exc
        try:
            name = json.loads(said(reply))["name"]
        except (ValueError, KeyError, TypeError) as exc:
            if finish_reason(reply) == "length":
                raise PhotoError(
                    f"the answer was cut off after {self.max_new_tokens} tokens. "
                    "Raise --max-new-tokens"
                ) from exc
            raise PhotoError(f"the answer wasn't the JSON asked for: {said(reply)[:80]!r}") from exc
        if not isinstance(name, str) or not name.strip():
            raise PhotoError("the server gave an empty name")
        return name.strip()

    def _chat(self, picture: str, question: str, shape: dict, max_tokens: int) -> dict:
        body = {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{picture}"},
                        },
                        {"type": "text", "text": question},
                    ],
                }
            ],
            "temperature": 0,
            "max_tokens": max_tokens,
            "stream": False,
            # The full OpenAI form. Shorter ones that look right are ignored without an error.
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "photo", "strict": True, "schema": shape},
            },
            # A model that thinks first can escape the rule, and takes far longer.
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if self.asked_model:
            body["model"] = self.asked_model
        for wait in (*RETRY_AFTER, None):
            try:
                return self._send("POST", "/v1/chat/completions", body, seconds=REPLY_SECONDS)
            except ServerGone:
                if wait is None or (self._process and self._process.ended()):
                    raise
                log.info("The connection to the server broke. Trying again in %s s", wait)
                self._sleep(wait)
        raise AssertionError("unreachable")

    # ── The connection ───────────────────────────────────────────────────────

    def _send(self, method: str, page: str, body: dict | None = None, *, seconds: float) -> dict:
        """One request. Goes straight to the server: no proxy, and no redirect is followed."""
        if self._stopping or shutdown.requested:
            raise Stopped
        headers = {"Accept": "application/json", "Connection": "close"}
        if self.key:
            headers["Authorization"] = f"Bearer {self.key}"
        data = None
        if body is not None:
            data = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
        connection = self.address.connect(seconds)
        with self._lock:
            self._open.add(connection)
        try:
            if self._stopping:  # stop() may have come just before this connection was listed
                raise Stopped
            connection.request(method, self.address.path + page, data, headers)
            self._wait_for_answer(connection.sock, seconds)
            answer = connection.getresponse()
            status, text = answer.status, answer.read().decode("utf-8", "replace")
        except TimeoutError:
            raise
        except (OSError, http.client.HTTPException) as exc:
            if self._stopping:
                raise Stopped from exc
            raise ServerGone(str(exc) or type(exc).__name__) from exc
        finally:
            with self._lock:
                self._open.discard(connection)
            connection.close()
        if status != 200:
            raise Refused(status, error_text(text))
        try:
            return json.loads(text)
        except ValueError:
            return {}

    def _wait_for_answer(self, sock: socket.socket, seconds: float) -> None:
        """Wait in short steps, because Windows doesn't wake a thread whose connection is cut."""
        until = time.monotonic() + seconds
        with selectors.DefaultSelector() as selector:
            selector.register(sock, selectors.EVENT_READ)
            while not selector.select(0.1):
                if self._stopping or shutdown.requested:
                    raise Stopped
                if time.monotonic() > until:
                    raise TimeoutError

    def _sleep(self, seconds: float) -> None:
        until = time.monotonic() + seconds
        while time.monotonic() < until:
            if self._stopping or shutdown.requested:
                raise Stopped
            time.sleep(0.05)

    def _gone(self, exc: Exception) -> EngineError:
        if self._process and self._process.ended():
            return EngineError(self._process.why_it_ended())
        return EngineError(f"The server at {self.address.shown} stopped answering ({exc})")

    def _key_problem(self) -> str:
        given = "didn't accept the key in" if self.key else "wants a key. Put it in"
        return f"The server at {self.address.shown} {given} the environment variable {KEY_VARIABLE}"

    def stop(self) -> None:
        self._stopping = True
        with self._lock:
            for connection in self._open:
                try:
                    connection.sock.shutdown(socket.SHUT_RDWR)
                except (OSError, AttributeError):
                    pass  # it ended by itself

    def close(self) -> None:
        self.stop()
        if self._process:
            self._process.stop()

    def report(self) -> list[tuple[str, str]]:
        return [
            ("Server", self.address.shown + (" (started by Dubframe)" if self._process else "")),
            ("Model", self.model + (" (Dubframe's default)" if self.is_default else "")),
            ("JSON rule", "followed"),
            ("Test picture", f"{self.test_colour} (it is green), in {self.test_seconds:.1f} s"),
            ("Photos at once", str(self.at_once)),
        ]


def said(reply: dict) -> str:
    """The text of an answer, or nothing when the reply has another shape."""
    try:
        return strip_thinking_tokens(reply["choices"][0]["message"]["content"] or "")
    except (KeyError, IndexError, TypeError):
        return ""


def finish_reason(reply: dict) -> str | None:
    try:
        return reply["choices"][0]["finish_reason"]
    except (KeyError, IndexError, TypeError):
        return None


def error_text(text: str) -> str:
    """The message inside an error reply. The servers each wrap it their own way."""
    try:
        found = json.loads(text)
        for key in ("error", "detail", "message"):
            if isinstance(found, dict) and key in found:
                found = found[key]
        text = found if isinstance(found, str) else json.dumps(found)
    except ValueError:
        pass
    return " ".join(text.split())[:300] or "no reason given"
