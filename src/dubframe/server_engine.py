"""Get captions from a model server on this computer, such as TabbyAPI or llama.cpp.

Both speak the OpenAI chat format, so only the address differs. The server is told to answer in
JSON of a fixed shape. Some servers and settings ignore that rule without a word, so it is tried
on a small test picture before the first photo.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import re
import threading
import time

from PIL import Image

from .engine import DEFAULT_MODEL, EngineError, PhotoError, strip_thinking_tokens
from .model_server import (
    OTHER,
    ROUTER,
    SINGLE,
    ModelServer,
    Offer,
    Refused,
    ServerGone,
    Stopped,
    last_part,
    path_of,
    same_model,
    sees_photos,
)

log = logging.getLogger(__name__)

REPLY_SECONDS = 600  # a large photo on a processor alone can take minutes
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
        replace_model: bool = False,
    ):
        self.server = ModelServer(address, allow_remote=allow_remote)
        self.prompt = f"{prompt} {ASK_FOR_JSON}"
        self.max_pixels = max_pixels
        self.max_new_tokens = max_new_tokens
        self._lock = threading.Lock()
        self._failures = 0
        try:
            self.server.start(start_command)
            self._choose((model or "").strip() or None, replace_model)
            self._check(at_once)
        except Stopped:
            self.close()
            raise EngineError("Stopped before the server was ready") from None
        except BaseException:
            self.close()
            raise

    # ── Before the first photo ───────────────────────────────────────────────

    def _choose(self, wanted: str | None, replace_model: bool) -> None:
        listing, offer = self.server.make_ready(wanted, replace_loaded=replace_model)
        self.offer = offer or Offer("")
        self._kind = listing.kind
        # Only these two go by the name in a request. The others use what they have loaded, and
        # TabbyAPI can even be set to load what a request names, so it is never given one.
        self._sent_name = self.offer.name if self._kind in (ROUTER, OTHER) else ""
        self._named = bool(wanted)

    def _check(self, at_once: int | None) -> None:
        # A llama.cpp with several models loads the one that this page is asked about.
        if sees_photos(self._about()) is False:
            raise EngineError(self.server.blind(self.offer.name or "The model"))
        started = time.monotonic()
        reply = self._ask_test_question()
        self.test_seconds = time.monotonic() - started

        self._answers_as = str(reply.get("model") or "")
        if self._sent_name and not same_model(self._answers_as, self._sent_name):
            raise EngineError(
                f"The server at {self.server.address.shown} was asked for {self._sent_name}, but "
                f"the answer came from {self._answers_as or 'a model it did not name'}"
            )
        if not self.offer.name:
            self.offer = Offer(self._answers_as or "unknown")
        about = self._about()
        self._path = path_of(about) or self.offer.where
        if self.offer.where not in (None, self._path):
            raise EngineError(self._changed_to(self._path))
        self.model = self.offer.file if self._kind == SINGLE else self.offer.name
        if not self._named and not self.offer.is_default:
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
            "model_file": self._model_file(),
            "model_size": self.offer.size,
            "prompt": self.prompt,
            "shape": NAME_SHAPE,
            "max_pixels": self.max_pixels,
            "max_new_tokens": self.max_new_tokens,
        }

    def _about(self) -> dict:
        return self.server.about(self._sent_name if self._kind == ROUTER else None)

    def _model_file(self) -> str | None:
        """Tells apart two models that a server gives one name. Moving a file changes nothing."""
        if not self._path:
            return None
        if self._path.lower().endswith(".gguf"):
            return last_part(self._path)
        # A folder can be called "8.0bpw", inside one with the name of the model.
        return "/".join(re.split(r"[/\\]+", self._path.rstrip("/\\"))[-2:])

    def _changed_to(self, now: str) -> str:
        return (
            f"The server at {self.server.address.shown} changed its model during this run, from "
            f"{self.offer.name} to {now}. Another program may be using it"
        )

    def _ask_test_question(self) -> dict:
        picture = self.prepare(Image.new("RGB", (256, 256), (0, 200, 0)))
        try:
            reply = self._chat(picture, TEST_QUESTION, TEST_SHAPE, 64)
        except Refused as exc:
            if exc.status in (401, 403):
                raise EngineError(self.server.key_problem()) from exc
            raise EngineError(
                f"The server at {self.server.address.shown} couldn't handle a test picture ({exc})"
            ) from exc
        except (ServerGone, TimeoutError) as exc:
            raise self.server.gone(exc) from exc
        try:
            self.test_colour = json.loads(said(reply))["main_colour"]
            followed = self.test_colour in TEST_COLOURS
        except (ValueError, KeyError, TypeError):
            followed = False
        if not followed:
            raise EngineError(
                f"The server at {self.server.address.shown} ignores the rule to answer in JSON, so "
                f"its names can't be relied on. It answered {said(reply)[:80]!r}. Update the "
                "server, or check that thinking is off for this model"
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
                raise EngineError(self.server.key_problem()) from exc
            raise PhotoError(f"the server gave {exc}") from exc
        except TimeoutError as exc:
            raise PhotoError(f"the server took over {REPLY_SECONDS // 60} minutes") from exc
        except ServerGone as exc:
            raise self.server.gone(exc) from exc
        self._check_the_model(reply)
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

    def _check_the_model(self, reply: dict) -> None:
        """Stop the run when another model answered, so that its caption is never kept."""
        answered = str(reply.get("model") or "")
        if answered != self._answers_as:
            raise EngineError(self._changed_to(answered or "a model it doesn't name"))
        if self._path and self._kind != ROUTER:
            # Two folders can have the same name. A server that says nothing now has answered with
            # the right name, and is asked again with the next photo.
            try:
                path = path_of(self.server.about())
            except (EngineError, Stopped):
                return
            if path not in (None, self._path):
                raise EngineError(self._changed_to(path))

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
        if self._sent_name:
            body["model"] = self._sent_name
        for wait in (*RETRY_AFTER, None):
            try:
                return self.server.send("POST", "/v1/chat/completions", body, seconds=REPLY_SECONDS)
            except ServerGone:
                if wait is None or self.server.has_ended():
                    raise
                log.info("The connection to the server broke. Trying again in %s s", wait)
                self.server.sleep(wait)
        raise AssertionError("unreachable")

    def stop(self) -> None:
        self.server.stop()

    def close(self) -> None:
        self.server.close()

    def report(self) -> list[tuple[str, str]]:
        started = " (started by Dubframe)" if self.server.was_started_here else ""
        return [
            ("Server", self.server.address.shown + started),
            ("Model", self.model + (" (Dubframe's default)" if self.offer.is_default else "")),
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
