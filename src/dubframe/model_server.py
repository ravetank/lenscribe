"""The connection to a model server, and which of its models a run uses.

A model server answers with whatever it has loaded, and most ignore a name they don't have. So the
model a run asked for is looked up here first, loaded when the server allows that, and a run never
begins with another one.
"""

from __future__ import annotations

import http.client
import ipaddress
import json
import logging
import os
import re
import selectors
import socket
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from urllib.parse import quote, urlsplit

from . import shutdown
from .engine import DEFAULT_MODEL, EngineError, ModelInUse, is_default_model
from .server_process import ServerProcess

log = logging.getLogger(__name__)

DEFAULT_SERVER = "http://127.0.0.1:8080"
KEY_VARIABLE = "DUBFRAME_API_KEY"

CONNECT_SECONDS = 5
START_SECONDS = 900  # reading a large model from a hard disk can take minutes

# What kind of server it is, by how it handles models.
ROUTER = "a llama.cpp that holds several models"
SINGLE = "a llama.cpp that was started with one model"
TABBY = "TabbyAPI"
OTHER = "another server"


class ServerGone(Exception):
    """The connection broke, or there was none."""


class Refused(Exception):
    """The server answered with an error."""

    def __init__(self, status: int, message: str):
        super().__init__(f"error {status}: {message}")
        self.status = status


class NotLoaded(Exception):
    """TabbyAPI said why it couldn't load a model."""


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


@dataclass(frozen=True)
class Offer:
    """A model that a server has."""

    name: str
    loaded: bool = False
    sees: bool | None = None  # whether it can see photos. None when the server doesn't say
    size: int | None = None
    where: str | None = None  # its file or folder. Only known for the loaded one

    @property
    def is_default(self) -> bool:
        return is_default_model(self.name) or is_default_model(self.where or "")

    @property
    def file(self) -> str:
        """The name of its file or folder, or else what the server calls it."""
        return last_part(self.where or self.name)


@dataclass(frozen=True)
class Listing:
    """What a server says about its models."""

    kind: str
    offers: tuple[Offer, ...]
    may_load: bool = False  # whether Dubframe can have it load another one

    @property
    def loaded(self) -> Offer | None:
        """The one model that answers. A server that holds several has no such model."""
        if self.kind == ROUTER:
            return None
        return next((offer for offer in self.offers if offer.loaded), None)

    @property
    def note(self) -> str:
        """Why there may be more models than are listed, or none to choose from."""
        if self.kind == SINGLE:
            return (
                "This llama.cpp was started with one model. Start it with --models-dir or "
                "--models-preset instead of a model to choose between several"
            )
        if self.kind == TABBY and not self.may_load:
            return (
                "TabbyAPI only shows and loads its other models for its admin key. Put that key in "
                f"the environment variable {KEY_VARIABLE}, or in the window's Key box"
            )
        return ""


def tidy(name: str) -> str:
    return name.strip().replace("\\", "/").rstrip("/").lower().removesuffix(".gguf")


def last_part(path: str) -> str:
    return re.split(r"[/\\]", path.rstrip("/\\"))[-1]


def same_model(first: str, second: str) -> bool:
    """Whether two names mean one model. Either can be the end of the other, as in a path."""
    first, second = tidy(first), tidy(second)
    return first == second or first.endswith("/" + second) or second.endswith("/" + first)


def matching(wanted: str, offers: tuple[Offer, ...]) -> list[Offer]:
    """The models that a name can mean: the exact name first, then a looser reading of it."""
    if wanted == DEFAULT_MODEL:
        return [offer for offer in offers if offer.is_default]
    end = "/" + tidy(wanted)
    looser: tuple[Callable[[Offer], bool], ...] = (
        lambda offer: offer.name == wanted,
        lambda offer: tidy(offer.name) == tidy(wanted),
        # Only the end of a longer name or path was given.
        lambda offer: tidy(offer.name).endswith(end) or f"/{tidy(offer.where or '')}".endswith(end),
        # More than the server's own name was given. Its path would have told, where there is one,
        # because folders such as "8.0bpw" exist for many models.
        lambda offer: not offer.where and end.endswith("/" + tidy(offer.name)),
    )
    for fits in looser:
        if found := [offer for offer in offers if fits(offer)]:
            return found
    return []


def names_of(offers) -> str:
    return ", ".join(offer.name for offer in offers) or "none"


class ModelServer:
    """A model server, on this computer unless something else was allowed."""

    def __init__(self, address: str, *, allow_remote: bool = False, key: str | None = None):
        self.address = Address(address, allow_remote=allow_remote)
        self.key = (os.environ.get(KEY_VARIABLE, "") if key is None else key).strip()
        self._lock = threading.Lock()
        self._open: set[http.client.HTTPConnection] = set()
        self._stopping = False
        self._process: ServerProcess | None = None

    @property
    def was_started_here(self) -> bool:
        return self._process is not None

    def has_ended(self) -> bool:
        return self._process is not None and self._process.ended()

    # ── Starting ─────────────────────────────────────────────────────────────

    def start(self, command: str | None = None, *, patience: float = START_SECONDS) -> None:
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
            if time.monotonic() - waited > patience:
                raise EngineError(
                    f"{self.address.shown} still wasn't ready after {patience / 60:.2g} minutes"
                )
            if time.monotonic() - said > 15:
                log.warning("Waiting until the server at %s is ready", self.address.shown)
                said = time.monotonic()
            self.sleep(0.5)
            up = self._health()

    def _health(self) -> bool | None:
        """Whether the server is ready. None means that nothing answers."""
        try:
            self.send("GET", "/health", seconds=CONNECT_SECONDS)
        except ServerGone:
            return None
        except TimeoutError:
            return False
        except Refused as exc:
            # llama.cpp says 503 while it loads. A server without this page is up all the same.
            return exc.status != 503
        return True

    # ── Its models ───────────────────────────────────────────────────────────

    def about(self, model: str | None = None) -> dict:
        """What the server says about its model. TabbyAPI and llama.cpp both have this page."""
        page = "/props" + (f"?model={quote(model, safe='')}" if model else "")
        try:
            about = self.send("GET", page, seconds=START_SECONDS if model else 30)
        except Refused as exc:
            if exc.status in (401, 403):
                raise EngineError(self.key_problem()) from exc
            log.info("The server says nothing about its model (%s)", exc)
            return {}
        except TimeoutError:
            return {}
        except ServerGone as exc:
            raise self.gone(exc) from exc
        return about if isinstance(about, dict) else {}

    def look(self) -> Listing:
        """Every model the server shows, and which one is loaded."""
        about = self.about()
        path = path_of(about)
        cards = self._cards()
        offers = tuple(offer_of(card) for card in cards)
        makers = {card.get("owned_by") for card in cards}
        if about.get("role") == "router":
            return Listing(ROUTER, offers, may_load=True)
        permission = None if "llamacpp" in makers else self._permission()
        if permission or "tabbyAPI" in makers:
            return Listing(TABBY, mark_loaded(offers, path, about), permission == "admin")
        if path or "llamacpp" in makers:
            loaded = offers[0] if offers else Offer(last_part(path or "unknown"))
            return Listing(SINGLE, (as_loaded(loaded, path, about),))
        return Listing(OTHER, offers)

    def _cards(self) -> list[dict]:
        try:
            cards = self.send("GET", "/v1/models", seconds=30)["data"]
            return [card for card in cards if isinstance(card.get("id"), str)]
        except Refused as exc:
            if exc.status in (401, 403):
                raise EngineError(self.key_problem()) from exc
            log.info("The server doesn't list its models (%s)", exc)
        except (ServerGone, TimeoutError) as exc:
            raise self.gone(exc) from exc
        except (KeyError, TypeError, AttributeError):
            log.info("The server's list of models can't be read")
        return []

    def _permission(self) -> str | None:
        """What the key allows on TabbyAPI. Nothing else has this page."""
        try:
            permission = self.send("GET", "/v1/auth/permission", seconds=30).get("permission")
        except (Refused, TimeoutError, AttributeError):
            return None
        except ServerGone as exc:
            raise self.gone(exc) from exc
        return permission if isinstance(permission, str) else None

    def pick(self, wanted: str | None, listing: Listing) -> Offer:
        """The model that a name means, out of those the server has. Never another one.

        No name means Dubframe's default.
        """
        found = matching(wanted or DEFAULT_MODEL, listing.offers)
        if len(found) > 1 and (wanted or DEFAULT_MODEL) == DEFAULT_MODEL:
            # One that is loaded already saves the wait.
            found = sorted(found, key=lambda offer: (offer.sees is False, not offer.loaded))[:1]
        if len(found) > 1:
            raise EngineError(
                f"{wanted} can mean several models at {self.address.shown}: {names_of(found)}. "
                "Give more of the name"
            )
        if not found:
            shown = names_of(offer for offer in listing.offers if offer.sees is not False)
            missing = wanted or f"Dubframe's default, {DEFAULT_MODEL}. Name one with --model"
            raise EngineError(
                f"The server at {self.address.shown} doesn't have {missing}. "
                f"It has: {shown}" + (f". {listing.note}" if listing.note else "")
            )
        if found[0].sees is False:
            raise EngineError(self.blind(found[0].name))
        return found[0]

    def make_ready(
        self, wanted: str | None, *, replace_loaded: bool
    ) -> tuple[Listing, Offer | None]:
        """Find the model for this run, and have it loaded where the server allows that.

        Gives no model only for a server that names none, when none was asked for.
        """
        listing = self.look()
        if listing.kind == ROUTER:
            return listing, self.pick(wanted, listing)  # it loads what a request names
        if listing.kind == OTHER:
            if not listing.offers:
                return listing, Offer(wanted) if wanted else None
            if not wanted and len(listing.offers) == 1:
                return listing, listing.offers[0]
            return listing, self.pick(wanted, listing)
        loaded = listing.loaded
        if loaded and (not wanted or loaded in matching(wanted, listing.offers)):
            return listing, self._only_meaning(wanted, listing, loaded)
        if listing.kind == SINGLE:
            raise EngineError(
                f"The server at {self.address.shown} has {loaded.file}, and not {wanted}. "
                f"{listing.note}"
            )
        if not listing.may_load:
            has = f"has {loaded.name} loaded, and not {wanted}" if loaded else "has no model loaded"
            raise EngineError(f"The server at {self.address.shown} {has}. {listing.note}")
        offer = self.pick(wanted, listing)
        if loaded and not replace_loaded:
            raise ModelInUse(
                f"The server at {self.address.shown} has {loaded.name} loaded, which another "
                f"program may be using. To unload it and load {offer.name}, add --replace-model"
            )
        return self._load(offer, loaded)

    def _only_meaning(self, wanted: str | None, listing: Listing, loaded: Offer) -> Offer:
        """The loaded model, unless the name can also mean another one."""
        if wanted and wanted != DEFAULT_MODEL:
            return self.pick(wanted, listing)
        if loaded.sees is False:
            raise EngineError(self.blind(loaded.name))
        return loaded

    def _load(self, offer: Offer, before: Offer | None) -> tuple[Listing, Offer]:
        log.warning(
            "Loading %s in TabbyAPI%s", offer.name, f" in place of {before.name}" if before else ""
        )
        try:
            self.load(offer.name)
        except EngineError as exc:
            # TabbyAPI unloads the old model first, so it may be gone too.
            lost = before and not self.look().loaded
            raise EngineError(
                f"{exc}" + (f". It unloaded {before.name} for this" if lost else "")
            ) from exc
        listing = self.look()
        if not listing.loaded or listing.loaded.name != offer.name:
            has = listing.loaded.name if listing.loaded else "nothing"
            raise EngineError(
                f"TabbyAPI was asked to load {offer.name}, but it has {has} loaded. "
                "Another program may be changing its model"
            )
        if listing.loaded.sees is False:
            raise EngineError(self.blind(offer.name))
        return listing, listing.loaded

    def blind(self, name: str) -> str:
        return (
            f"{name} at {self.address.shown} was loaded without vision, so it can't see "
            "photos. In TabbyAPI, set vision: true. In llama.cpp, add the model's --mmproj file"
        )

    def load(self, name: str) -> None:
        """Have TabbyAPI load a model. It unloads the one it has first."""
        outcome: list[BaseException | None] = []

        def ask() -> None:
            try:
                # Without a time limit of our own on each step, because it reports as it goes.
                self.send(
                    "POST",
                    "/v1/model/load",
                    {"model_name": name, "vision": True},
                    seconds=START_SECONDS,
                    read=check_loading,
                )
                outcome.append(None)
            except BaseException as exc:
                outcome.append(exc)

        # On the side, so that Ctrl+C works while the server sends nothing for a long time.
        worker = threading.Thread(target=ask, daemon=True)
        worker.start()
        said = time.monotonic()
        while worker.is_alive():
            if time.monotonic() - said > 15:
                log.warning("Waiting until TabbyAPI has loaded %s", name)
                said = time.monotonic()
            self.sleep(0.05)
        problem = outcome[0]
        if isinstance(problem, NotLoaded | Refused | ServerGone | TimeoutError):
            raise EngineError(f"TabbyAPI couldn't load {name} ({problem})") from problem
        if problem:
            raise problem

    # ── The connection ───────────────────────────────────────────────────────

    def send(
        self,
        method: str,
        page: str,
        body: dict | None = None,
        *,
        seconds: float,
        read: Callable[[str], dict] | None = None,
    ) -> dict:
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
        if read:
            return read(text)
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

    def sleep(self, seconds: float) -> None:
        until = time.monotonic() + seconds
        while time.monotonic() < until:
            if self._stopping or shutdown.requested:
                raise Stopped
            time.sleep(0.05)

    def gone(self, exc: Exception) -> EngineError:
        if self._process and self._process.ended():
            return EngineError(self._process.why_it_ended())
        return EngineError(f"The server at {self.address.shown} stopped answering ({exc})")

    def key_problem(self) -> str:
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


def look_up(server: ModelServer, command: str | None = None, **options) -> Listing:
    """What a server has, for a person to choose from. Nothing is loaded or changed."""
    try:
        server.start(command, **options)
        return server.look()
    except Stopped:
        raise EngineError("Stopped before the server had answered") from None
    finally:
        server.close()


# ── What the servers' answers mean ───────────────────────────────────────────


def offer_of(card: dict) -> Offer:
    status = card.get("status")
    state = status.get("value") if isinstance(status, dict) else None
    about = card.get("architecture")
    kinds = about.get("input_modalities") if isinstance(about, dict) else None
    meta = card.get("meta")
    size = meta.get("size") if isinstance(meta, dict) else None
    return Offer(
        card["id"],
        loaded=state in ("loaded", "sleeping"),
        sees="image" in kinds if isinstance(kinds, list) and kinds else None,
        size=size if isinstance(size, int) and size > 0 else None,
    )


def sees_photos(about: dict) -> bool | None:
    kinds = about.get("modalities")
    sees = kinds.get("vision") if isinstance(kinds, dict) else None
    return sees if isinstance(sees, bool) else None


def path_of(about: dict) -> str | None:
    """Where the loaded model is."""
    path = about.get("model_path")
    return path if isinstance(path, str) and path else None


def as_loaded(offer: Offer, path: str | None, about: dict) -> Offer:
    return replace(offer, loaded=True, sees=sees_photos(about), where=path)


def mark_loaded(offers: tuple[Offer, ...], path: str | None, about: dict) -> tuple[Offer, ...]:
    """Mark the model that TabbyAPI has loaded. It lists them by where they are in its folder."""
    if not path:
        return offers
    # It gives a size for the loaded one only.
    ours = [offer for offer in offers if offer.size]
    if len(ours) != 1:
        ours = [offer for offer in offers if f"/{tidy(path)}".endswith("/" + tidy(offer.name))]
    if not ours:  # it can be loaded from outside the folder that is listed
        return (*offers, as_loaded(Offer(last_part(path)), path, about))
    loaded = max(ours, key=lambda offer: len(offer.name))
    return tuple(as_loaded(o, path, about) if o is loaded else o for o in offers)


def check_loading(text: str) -> dict:
    """Read TabbyAPI's report on loading a model, line by line. It says 200 even when it fails."""
    last = {}
    for line in text.splitlines():
        if not line.startswith("data:"):
            continue
        try:
            last = json.loads(line.removeprefix("data:"))
        except ValueError:
            continue
        if isinstance(last, dict) and "error" in last:
            raise NotLoaded(error_text(json.dumps(last)))
    if not isinstance(last, dict) or last.get("status") != "finished":
        raise ServerGone("it never said that it was done")
    return last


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
