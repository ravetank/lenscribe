"""The window. Every action in it runs the ``dubframe`` command as a separate process."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import queue
import shlex
import subprocess
import sys
import threading
import tkinter as tk
from collections import OrderedDict
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from . import journal, shutdown
from .captions import OLD_FILE as OLD_CAPTIONS_FILE
from .captions import default_path as default_captions_path
from .checks import CheckedCsv, check_csv, place
from .cli import DEFAULT_GPU, DEFAULT_QUANT, MODEL_IN_USE, parse_args
from .engine import DEFAULT_MODEL, EngineError
from .folders import settings_folder
from .model_server import DEFAULT_SERVER, KEY_VARIABLE, Listing, ModelServer, look_up
from .proposals import CSV_ENCODING, CsvError, read_csv, replace_file
from .proposals import CSV_FIELDS as BACKEND_CSV_COLUMNS

try:
    from PIL import Image, ImageOps, ImageTk
except Exception:  # pragma: no cover
    Image = None
    ImageOps = None
    ImageTk = None

try:
    from slugify import slugify as external_slugify
except Exception:  # pragma: no cover
    external_slugify = None

APP_TITLE = "Dubframe"
CONFIG_FILE = "gui_settings.json"
OLD_CONFIG_FILE = "qwen_renamer_gui_config.json"

# -P keeps Python from importing files that happen to sit in the current folder. UTF-8 lets the
# log show file names in any language, on Windows too.
COMMAND = [sys.executable, "-P", "-X", "utf8", "-m", "dubframe"]

# A question box can't scroll, so the rest of a long list only goes in the console.
MOST_PROBLEMS_SHOWN = 10

# How long to wait for the list of models while a server is still loading one.
LOOK_UP_SECONDS = 60

WHEEL = ("<MouseWheel>", "<Button-4>", "<Button-5>")  # Windows, then up and down on Linux

_DEFAULTS = parse_args([])
BACKEND_DEFAULT_QUANT = DEFAULT_QUANT
BACKEND_DEFAULT_MAX_TOKENS = str(_DEFAULTS.max_new_tokens)
BACKEND_DEFAULT_MAX_PIXELS = str(_DEFAULTS.max_pixels)
BACKEND_DEFAULT_GPU = str(DEFAULT_GPU)
BACKEND_DEFAULT_PREFETCH = str(_DEFAULTS.prefetch)
BACKEND_DEFAULT_LIMIT = str(_DEFAULTS.limit)
BACKEND_DEFAULT_MAX_SLUG = str(_DEFAULTS.max_slug_length)
BACKEND_STATUSES = ("ready", "same-name", "error")

THUMB_SIZE = (144, 144)
PREVIEW_SIZE = (700, 520)
THUMBNAIL_BATCH = 18
THUMBNAIL_CACHE_LIMIT = 400
PREVIEW_CACHE_LIMIT = 24

DARK = {
    "bg": "#17181c",
    "panel": "#202228",
    "panel_alt": "#262930",
    "fg": "#f0f2f5",
    "muted": "#b2b8c3",
    "border": "#383c46",
    "accent": "#5b8cff",
    "accent_soft": "#23375c",
    "success": "#254f36",
    "warning": "#5a4b1f",
    "error": "#5d2525",
    "tree": "#1f2127",
    "input": "#111318",
    "console": "#0f1115",
}
LIGHT = {
    "bg": "#f3f4f7",
    "panel": "#ffffff",
    "panel_alt": "#eef2f7",
    "fg": "#111317",
    "muted": "#5e6470",
    "border": "#c8ced8",
    "accent": "#2f6dff",
    "accent_soft": "#d9e6ff",
    "success": "#e5f6e9",
    "warning": "#fff4d6",
    "error": "#fde7e7",
    "tree": "#ffffff",
    "input": "#ffffff",
    "console": "#fafafa",
}


def normalize_path(path_str: str) -> str:
    return str(Path(path_str).expanduser()) if path_str else ""


def open_in_system(path: Path) -> None:
    if os.name == "nt":
        os.startfile(str(path))
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(path)])
    else:
        subprocess.Popen(["xdg-open", str(path)])


def safe_int(text: str, *, default: int, minimum: int = 0) -> int:
    try:
        value = int(str(text).strip())
    except Exception:
        return default
    return value if value >= minimum else default


def human_bytes(text: str) -> str:
    size = safe_int(text, default=0, minimum=0)
    if size < 1024:
        return f"{size} B"
    for unit in ("KB", "MB", "GB", "TB"):
        size /= 1024.0
        if size < 1024.0:
            return f"{size:.1f} {unit}"
    return f"{size:.1f} PB"


def build_slug(text: str, max_length: int) -> str:
    cleaned = str(text or "").strip().lower()
    if external_slugify is not None:
        result = external_slugify(
            cleaned, separator="-", lowercase=True, max_length=max_length
        ).strip("-_")
        return result or "untitled"

    pieces: list[str] = []
    prev_dash = False
    for char in cleaned:
        if char.isalnum():
            pieces.append(char)
            prev_dash = False
        elif char in {" ", "-", "_"}:
            if not prev_dash:
                pieces.append("-")
                prev_dash = True
    result = "".join(pieces).strip("-")
    return (
        (result[:max_length].strip("-_") or "untitled")
        if max_length > 0
        else (result or "untitled")
    )


def original_name_for(row: dict[str, str]) -> str:
    return Path(row.get("source_path", "")).name


def row_changed(row: dict[str, str]) -> bool:
    return bool(row.get("proposed_name", "")) and row.get("proposed_name", "") != original_name_for(
        row
    )


def palette_for(theme_name: str) -> dict[str, str]:
    return DARK if theme_name == "dark" else LIGHT


def same_path(first: str | Path, second: str | Path) -> bool:
    return bool(first and second) and place(Path(first).expanduser()) == place(
        Path(second).expanduser()
    )


class ScrollFrame(ttk.Frame):
    """Holds a page that gets a scrollbar when the window is too low to show all of it."""

    def __init__(self, master: tk.Misc, **options):
        super().__init__(master, **options)
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(0, weight=1)
        self.canvas = tk.Canvas(self, highlightthickness=0, borderwidth=0)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.bar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=self.bar.set)
        self.page = ttk.Frame(self.canvas, style="Card.TFrame")
        self.item = self.canvas.create_window(0, 0, anchor="nw", window=self.page)
        for widget in (self.canvas, self.page):
            widget.bind("<Configure>", self._fit)
        for turn in WHEEL:
            self.bind_all(turn, self._wheel, add="+")

    def _fit(self, _event) -> None:
        self.canvas.itemconfigure(self.item, width=self.canvas.winfo_width())
        self.canvas.configure(scrollregion=(0, 0, 0, self.page.winfo_reqheight()))
        if self.is_cut_off():
            self.bar.grid(row=0, column=1, sticky="ns")
        else:
            self.bar.grid_remove()
            self.canvas.yview_moveto(0)

    def is_cut_off(self) -> bool:
        return self.page.winfo_reqheight() > self.canvas.winfo_height()

    def keep_value(self, box: ttk.Combobox) -> None:
        """Scroll the page when the wheel turns over this box. Tk would change what it holds."""

        def scroll(event) -> str:
            self._wheel(event)
            return "break"

        for turn in WHEEL:
            box.bind(turn, scroll)

    def _wheel(self, event) -> None:
        try:
            over = self.winfo_containing(event.x_root, event.y_root)
        except KeyError:  # over the open list of a combobox, which Tkinter doesn't know
            return
        if over is None or not str(over).startswith(str(self)) or not self.is_cut_off():
            return
        up = event.num == 4 or event.delta > 0
        self.canvas.yview_scroll(-2 if up else 2, "units")


class LogConsole(ttk.Frame):
    def __init__(self, master: tk.Misc, palette: dict[str, str]):
        super().__init__(master)
        self.palette = palette
        self.text = tk.Text(self, wrap="word", height=8, relief="flat", borderwidth=0)
        self.scroll = ttk.Scrollbar(self, orient="vertical", command=self.text.yview)
        self.text.configure(yscrollcommand=self.scroll.set)
        self.text.grid(row=0, column=0, sticky="nsew")
        self.scroll.grid(row=0, column=1, sticky="ns")
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(0, weight=1)
        self.text.configure(state="disabled")
        self.configure_theme(palette)

    def configure_theme(self, palette: dict[str, str]) -> None:
        self.palette = palette
        self.text.configure(
            bg=palette["console"],
            fg=palette["fg"],
            insertbackground=palette["fg"],
            selectbackground=palette["accent"],
            selectforeground=palette["fg"],
        )
        self.text.tag_configure("stdout", foreground=palette["fg"])
        self.text.tag_configure("stderr", foreground="#ff9b9b" if palette is DARK else "#b3261e")
        self.text.tag_configure("system", foreground=palette["muted"])

    def write_events(self, events: list[tuple[str, str]]) -> None:
        if not events:
            return
        self.text.configure(state="normal")
        for tag, msg in events:
            if tag == "stdout":
                self.text.insert("end", msg, ("stdout",))
            elif tag == "stderr":
                self.text.insert("end", msg, ("stderr",))
            else:
                self.text.insert("end", msg, ("system",))
        self.text.see("end")
        self.text.configure(state="disabled")

    def clear(self) -> None:
        self.text.configure(state="normal")
        self.text.delete("1.0", "end")
        self.text.configure(state="disabled")


class CsvTable(ttk.Frame):
    def __init__(self, master: tk.Misc, palette: dict[str, str], on_select=None, on_edit=None):
        super().__init__(master)
        self.palette = palette
        self.on_select = on_select
        self.on_edit = on_edit
        self.rows: list[dict[str, str]] = []
        self.filtered_indices: list[int] = []
        self.item_to_index: dict[str, int] = {}
        self.edit_widget: tk.Entry | None = None
        self.editing_item: str | None = None

        columns = ("status", "proposed_name", "caption", "dimensions", "size_bytes", "source_path")
        self.tree = ttk.Treeview(self, columns=columns, show="headings", selectmode="browse")
        yscroll = ttk.Scrollbar(self, orient="vertical", command=self.tree.yview)
        xscroll = ttk.Scrollbar(self, orient="horizontal", command=self.tree.xview)

        self.tree.grid(row=0, column=0, sticky="nsew")
        yscroll.grid(row=0, column=1, sticky="ns")
        xscroll.grid(row=1, column=0, sticky="ew")
        self.tree.configure(yscrollcommand=yscroll.set, xscrollcommand=xscroll.set)

        self.tree.heading("status", text="Status")
        self.tree.heading("proposed_name", text="Proposed name")
        self.tree.heading("caption", text="Caption")
        self.tree.heading("dimensions", text="Dimensions")
        self.tree.heading("size_bytes", text="Bytes")
        self.tree.heading("source_path", text="Source path")

        self.tree.column("status", width=100, anchor="w", stretch=False)
        self.tree.column("proposed_name", width=330, anchor="w")
        self.tree.column("caption", width=350, anchor="w")
        self.tree.column("dimensions", width=110, anchor="center", stretch=False)
        self.tree.column("size_bytes", width=120, anchor="e", stretch=False)
        self.tree.column("source_path", width=600, anchor="w")

        self.tree.bind("<<TreeviewSelect>>", self._handle_select)
        self.tree.bind("<Double-1>", self._begin_edit)

        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(0, weight=1)
        self.configure_tags(palette)

    def configure_tags(self, palette: dict[str, str]) -> None:
        self.palette = palette
        self.tree.tag_configure("ready", background=palette["success"])
        self.tree.tag_configure("same-name", background=palette["warning"])
        self.tree.tag_configure("error", background=palette["error"])
        self.tree.tag_configure("changed", background=palette["accent_soft"])

    def set_rows(
        self,
        rows: list[dict[str, str]],
        filtered_indices: list[int],
        selected_index: int | None = None,
    ) -> None:
        self.rows = rows
        self.filtered_indices = filtered_indices

        current_item = self.tree.selection()
        if selected_index is None and current_item:
            selected_index = self.item_to_index.get(current_item[0])

        self.tree.delete(*self.tree.get_children())
        self.item_to_index.clear()

        selected_item_id: str | None = None
        for idx in filtered_indices:
            row = rows[idx]
            status = str(row.get("status", "")).strip().lower()
            dims = (
                f"{row.get('width', '')}x{row.get('height', '')}"
                if row.get("width") and row.get("height")
                else ""
            )
            tags = [status] if status else []
            if row_changed(row):
                tags.append("changed")
            item_id = self.tree.insert(
                "",
                "end",
                values=(
                    row.get("status", ""),
                    row.get("proposed_name", ""),
                    row.get("caption", ""),
                    dims,
                    row.get("size_bytes", ""),
                    row.get("source_path", ""),
                ),
                tags=tuple(tags),
            )
            self.item_to_index[item_id] = idx
            if idx == selected_index:
                selected_item_id = item_id

        if selected_item_id:
            self.tree.selection_set(selected_item_id)
            self.tree.focus(selected_item_id)
            self.tree.see(selected_item_id)
        elif self.tree.get_children():
            first = self.tree.get_children()[0]
            self.tree.selection_set(first)
            self.tree.focus(first)

    def show_name(self, index: int, name: str) -> None:
        for item_id, item_index in self.item_to_index.items():
            if item_index == index:
                self.tree.set(item_id, "proposed_name", name)

    def get_selected_index(self) -> int | None:
        selected = self.tree.selection()
        if not selected:
            return None
        return self.item_to_index.get(selected[0])

    def select_index(self, index: int | None) -> None:
        if index is None:
            self.tree.selection_remove(self.tree.selection())
            return
        for item_id, item_index in self.item_to_index.items():
            if item_index == index:
                self.tree.selection_set(item_id)
                self.tree.focus(item_id)
                self.tree.see(item_id)
                return

    def _handle_select(self, _event) -> None:
        if self.on_select:
            self.on_select(self.get_selected_index())

    def _begin_edit(self, event) -> None:
        region = self.tree.identify("region", event.x, event.y)
        if region != "cell":
            return
        item_id = self.tree.identify_row(event.y)
        column_id = self.tree.identify_column(event.x)
        if not item_id or column_id != "#2":
            return

        self.close_editor(commit=False)
        bbox = self.tree.bbox(item_id, column_id)
        if not bbox:
            return
        x, y, width, height = bbox
        value = self.tree.set(item_id, "proposed_name")
        self.edit_widget = tk.Entry(
            self.tree,
            relief="flat",
            bd=1,
            highlightthickness=1,
            highlightbackground=self.palette["border"],
            highlightcolor=self.palette["accent"],
            bg=self.palette["input"],
            fg=self.palette["fg"],
            insertbackground=self.palette["fg"],
        )
        self.edit_widget.insert(0, value)
        self.edit_widget.select_range(0, "end")
        self.edit_widget.focus_set()
        self.edit_widget.place(x=x, y=y, width=width, height=height)
        self.edit_widget.bind("<Return>", lambda e: self.close_editor(commit=True))
        self.edit_widget.bind("<Escape>", lambda e: self.close_editor(commit=False))
        self.edit_widget.bind("<FocusOut>", lambda e: self.close_editor(commit=True))
        self.editing_item = item_id

    def close_editor(self, commit: bool) -> None:
        if self.edit_widget is None:
            return
        new_value = self.edit_widget.get().strip() if commit else None
        self.edit_widget.destroy()
        self.edit_widget = None

        if commit and self.editing_item and new_value is not None:
            idx = self.item_to_index.get(self.editing_item)
            changed = idx is not None and new_value != self.rows[idx].get("proposed_name", "")
            if changed and self.on_edit:
                self.on_edit(idx, new_value)

        self.editing_item = None


class ThumbnailBrowser(ttk.Frame):
    def __init__(self, master: tk.Misc, palette: dict[str, str], *, get_photo, on_select):
        super().__init__(master)
        self.palette = palette
        self.get_photo = get_photo
        self.on_select = on_select
        self.rows: list[dict[str, str]] = []
        self.filtered_indices: list[int] = []
        self.selected_index: int | None = None
        self.cards: dict[int, tk.Frame] = {}
        self.labels: dict[int, tk.Label] = {}
        self.photo_refs: dict[int, object] = {}
        self._render_after_id: str | None = None
        self._grid_after_id: str | None = None
        self._column_count = 1

        self.canvas = tk.Canvas(self, highlightthickness=0, borderwidth=0)
        self.scroll = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.inner = tk.Frame(self.canvas, borderwidth=0, highlightthickness=0)
        self.window_id = self.canvas.create_window((0, 0), window=self.inner, anchor="nw")

        self.canvas.configure(yscrollcommand=self.scroll.set)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.scroll.grid(row=0, column=1, sticky="ns")

        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(0, weight=1)

        self.inner.bind(
            "<Configure>", lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all"))
        )
        self.canvas.bind("<Configure>", self._on_canvas_configure)
        self.configure_theme(palette)

    def configure_theme(self, palette: dict[str, str]) -> None:
        self.palette = palette
        self.canvas.configure(bg=palette["tree"])
        self.inner.configure(bg=palette["tree"])
        for idx, card in self.cards.items():
            for child in card.winfo_children():
                if isinstance(child, tk.Label):
                    text_value = child.cget("text")
                    if text_value == "Loading…" or text_value == "No preview":
                        child.configure(fg=palette["muted"])
                    elif text_value == self.rows[idx].get("status", ""):
                        child.configure(fg=palette["muted"])
                    elif text_value == Path(self.rows[idx].get("source_path", "")).name:
                        child.configure(fg=palette["muted"])
                    else:
                        child.configure(fg=palette["fg"])
            self._style_card(card, selected=(idx == self.selected_index))

    def set_rows(
        self,
        rows: list[dict[str, str]],
        filtered_indices: list[int],
        selected_index: int | None = None,
    ) -> None:
        self.rows = rows
        self.filtered_indices = list(filtered_indices)
        self.selected_index = selected_index

        if self._render_after_id:
            self.after_cancel(self._render_after_id)
            self._render_after_id = None

        for child in list(self.inner.winfo_children()):
            child.destroy()
        self.cards.clear()
        self.labels.clear()
        self.photo_refs.clear()

        self._queue = list(self.filtered_indices)
        self._render_next_batch()

    def select_index(self, index: int | None) -> None:
        self.selected_index = index
        for card_index, card in self.cards.items():
            self._style_card(card, selected=(card_index == index))

    def _on_canvas_configure(self, event) -> None:
        self.canvas.itemconfigure(self.window_id, width=event.width)
        columns = max(1, event.width // 210)
        if columns != self._column_count:
            self._column_count = columns
            if self._grid_after_id:
                self.after_cancel(self._grid_after_id)
            self._grid_after_id = self.after(10, self._relayout_cards)

    def _render_next_batch(self) -> None:
        batch = self._queue[:THUMBNAIL_BATCH]
        self._queue = self._queue[THUMBNAIL_BATCH:]

        for idx in batch:
            row = self.rows[idx]
            card = tk.Frame(
                self.inner,
                bg=self.palette["panel"],
                highlightthickness=1,
                padx=8,
                pady=8,
            )
            image_label = tk.Label(
                card,
                text="Loading…",
                bg=self.palette["panel"],
                fg=self.palette["muted"],
                width=18,
                height=9,
                justify="center",
                wraplength=150,
            )
            title = tk.Label(
                card,
                text=row.get("proposed_name", "") or original_name_for(row),
                bg=self.palette["panel"],
                fg=self.palette["fg"],
                justify="left",
                anchor="w",
                wraplength=170,
                font=("Segoe UI", 9, "bold"),
            )
            subtitle = tk.Label(
                card,
                text=Path(row.get("source_path", "")).name,
                bg=self.palette["panel"],
                fg=self.palette["muted"],
                justify="left",
                anchor="w",
                wraplength=170,
            )
            status = tk.Label(
                card,
                text=row.get("status", ""),
                bg=self.palette["panel"],
                fg=self.palette["muted"],
                justify="left",
                anchor="w",
            )

            image_label.pack(fill="x")
            title.pack(fill="x", pady=(8, 0))
            subtitle.pack(fill="x")
            status.pack(fill="x", pady=(2, 0))

            for widget in (card, image_label, title, subtitle, status):
                widget.bind("<Button-1>", lambda e, row_index=idx: self._handle_click(row_index))

            self.cards[idx] = card
            self.labels[idx] = image_label

            photo = self.get_photo(Path(row.get("source_path", "")), THUMB_SIZE)
            if photo is not None:
                self.photo_refs[idx] = photo
                image_label.configure(image=photo, text="")
            else:
                image_label.configure(text="No preview")

        self._relayout_cards()
        self.select_index(self.selected_index)

        if self._queue:
            self._render_after_id = self.after(1, self._render_next_batch)
        else:
            self._render_after_id = None

    def _relayout_cards(self) -> None:
        for child in list(self.inner.grid_slaves()):
            child.grid_forget()
        for i in range(self._column_count):
            self.inner.grid_columnconfigure(i, weight=1, uniform="thumbs")
        for position, idx in enumerate(self.filtered_indices):
            card = self.cards.get(idx)
            if not card:
                continue
            row_num = position // self._column_count
            col_num = position % self._column_count
            card.grid(row=row_num, column=col_num, sticky="nsew", padx=8, pady=8)
            self._style_card(card, selected=(idx == self.selected_index))

    def _style_card(self, card: tk.Frame, *, selected: bool) -> None:
        border = self.palette["accent"] if selected else self.palette["border"]
        bg = self.palette["panel_alt"] if selected else self.palette["panel"]
        card.configure(bg=bg, highlightbackground=border)
        for child in card.winfo_children():
            if isinstance(child, tk.Label):
                child.configure(bg=bg)

    def _handle_click(self, index: int) -> None:
        self.select_index(index)
        self.on_select(index)


class App(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title(APP_TITLE)
        self.geometry("1540x1000")
        self.minsize(1240, 820)

        self.proc: subprocess.Popen[str] | None = None
        self.worker: threading.Thread | None = None
        self.output_queue: queue.Queue[tuple[str, str | Listing | EngineError]] = queue.Queue()
        self.last_launch: tuple[list[str], str] = ([], "")
        self.csv_rows: list[dict[str, str]] = []
        self.filtered_indices: list[int] = []
        self.selected_index: int | None = None
        self.dirty_csv = False
        self.edits = 0  # counts every edit, to tell whether any came during a run
        self.edits_at_launch = 0
        self.run_writes_csv = False
        self.shown_index: int | None = None  # the row the review panel shows
        self.loaded_csv: Path | None = None
        self.loaded_digest = ""
        self.csv_fields: list[str] = list(BACKEND_CSV_COLUMNS)
        self._syncing_selection = False
        self._auto_paths: dict[str, str] = {}
        self._thumb_cache: OrderedDict[tuple[str, int], object] = OrderedDict()
        self._preview_cache: OrderedDict[tuple[str, int], object] = OrderedDict()

        self.vars: dict[str, tk.Variable] = {}
        self.selected_vars: dict[str, tk.StringVar] = {}
        self.style = ttk.Style(self)

        self._build_variables()
        self._apply_theme(self.vars["theme"].get())
        self._build_ui()
        self._bind_variable_traces()
        self._refresh_derived_paths(force=True)
        self.load_config()

        self.after(90, self._drain_output_queue)
        self.protocol("WM_DELETE_WINDOW", self.on_close)

    def _build_variables(self) -> None:
        cwd = Path.cwd()
        self.vars = {
            "theme": tk.StringVar(value="dark"),
            "input_dir": tk.StringVar(value=str(cwd)),
            "csv_path": tk.StringVar(value=str(cwd / "proposals.csv")),
            "apply_csv_path": tk.StringVar(value=""),
            "rename_log": tk.StringVar(value=str(cwd / "rename_log.json")),
            "checkpoint": tk.StringVar(value=str(default_captions_path())),
            "output_dir": tk.StringVar(value=str(cwd / "renamed_output")),
            "log_file": tk.StringVar(value=""),
            "engine": tk.StringVar(value=_DEFAULTS.engine),
            "server": tk.StringVar(value=DEFAULT_SERVER),
            "start_server": tk.StringVar(value=""),
            "allow_remote_server": tk.BooleanVar(value=False),
            "model": tk.StringVar(value=""),
            "quant": tk.StringVar(value=BACKEND_DEFAULT_QUANT),
            "prompt": tk.StringVar(value=""),
            "max_new_tokens": tk.StringVar(value=BACKEND_DEFAULT_MAX_TOKENS),
            "max_pixels": tk.StringVar(value=BACKEND_DEFAULT_MAX_PIXELS),
            "gpu": tk.StringVar(value=BACKEND_DEFAULT_GPU),
            "prefetch": tk.StringVar(value=BACKEND_DEFAULT_PREFETCH),
            "limit": tk.StringVar(value=BACKEND_DEFAULT_LIMIT),
            "max_slug_length": tk.StringVar(value=BACKEND_DEFAULT_MAX_SLUG),
            "verbosity": tk.StringVar(value="0"),
            "recursive": tk.BooleanVar(value=True),
            "include_filesize": tk.BooleanVar(value=False),
            "copy_mode": tk.BooleanVar(value=False),
            "auto_load_csv": tk.BooleanVar(value=True),
            "auto_open_review": tk.BooleanVar(value=True),
            "follow_input_paths": tk.BooleanVar(value=True),
        }
        # Kept apart from the settings, because those are saved to a file.
        self.server_key = tk.StringVar(value="")

    def _bind_variable_traces(self) -> None:
        self.vars["theme"].trace_add(
            "write", lambda *_: self._apply_theme(self.vars["theme"].get())
        )
        self.vars["input_dir"].trace_add(
            "write", lambda *_: self._refresh_derived_paths(force=False)
        )
        self.vars["follow_input_paths"].trace_add(
            "write", lambda *_: self._refresh_derived_paths(force=True)
        )

    def _apply_theme(self, theme_name: str) -> None:
        palette = palette_for(theme_name)
        self.palette = palette
        self.style.theme_use("clam")

        self.configure(bg=palette["bg"])
        self.option_add("*tearOff", False)

        self.style.configure(".", background=palette["panel"], foreground=palette["fg"])
        self.style.configure("TFrame", background=palette["bg"])
        self.style.configure("Card.TFrame", background=palette["panel"])
        self.style.configure(
            "Header.TLabel",
            background=palette["bg"],
            foreground=palette["fg"],
            font=("Segoe UI", 16, "bold"),
        )
        self.style.configure(
            "Subheader.TLabel", background=palette["bg"], foreground=palette["muted"]
        )
        self.style.configure("TLabel", background=palette["panel"], foreground=palette["fg"])
        self.style.configure(
            "TLabelFrame",
            background=palette["panel"],
            foreground=palette["fg"],
            bordercolor=palette["border"],
        )
        self.style.configure(
            "TLabelFrame.Label", background=palette["panel"], foreground=palette["fg"]
        )
        self.style.configure(
            "TButton",
            background=palette["panel_alt"],
            foreground=palette["fg"],
            bordercolor=palette["border"],
            focusthickness=1,
            focuscolor=palette["accent"],
        )
        self.style.map("TButton", background=[("active", palette["accent_soft"])])
        self.style.configure(
            "Accent.TButton", background=palette["accent"], foreground=palette["fg"]
        )
        self.style.map("Accent.TButton", background=[("active", palette["accent"])])
        self.style.configure(
            "TEntry",
            fieldbackground=palette["input"],
            foreground=palette["fg"],
            insertcolor=palette["fg"],
            bordercolor=palette["border"],
        )
        self.style.configure(
            "TCombobox",
            fieldbackground=palette["input"],
            foreground=palette["fg"],
            insertcolor=palette["fg"],
            bordercolor=palette["border"],
            arrowsize=14,
        )
        self.style.map(
            "TCombobox",
            fieldbackground=[("readonly", palette["input"])],
            foreground=[("readonly", palette["fg"])],
            selectbackground=[("readonly", palette["accent"])],
            selectforeground=[("readonly", palette["fg"])],
        )
        self.style.configure("TCheckbutton", background=palette["panel"], foreground=palette["fg"])
        self.style.configure("TRadiobutton", background=palette["panel"], foreground=palette["fg"])
        self.style.configure("TNotebook", background=palette["bg"], borderwidth=0)
        self.style.configure(
            "TNotebook.Tab",
            background=palette["panel_alt"],
            foreground=palette["fg"],
            padding=(14, 8),
        )
        self.style.map("TNotebook.Tab", background=[("selected", palette["panel"])])
        self.style.configure(
            "Treeview",
            background=palette["tree"],
            fieldbackground=palette["tree"],
            foreground=palette["fg"],
            bordercolor=palette["border"],
            rowheight=26,
        )
        self.style.configure(
            "Treeview.Heading",
            background=palette["panel_alt"],
            foreground=palette["fg"],
            bordercolor=palette["border"],
        )
        self.style.map(
            "Treeview",
            background=[("selected", palette["accent"])],
            foreground=[("selected", palette["fg"])],
        )
        self.style.configure(
            "Vertical.TScrollbar", background=palette["panel_alt"], troughcolor=palette["panel"]
        )
        self.style.configure(
            "Horizontal.TScrollbar", background=palette["panel_alt"], troughcolor=palette["panel"]
        )
        self.style.configure("TPanedwindow", background=palette["bg"])
        self.style.configure("Sash", sashthickness=6, background=palette["border"])
        self.style.configure(
            "TProgressbar", background=palette["accent"], troughcolor=palette["panel_alt"]
        )
        self.style.configure("Status.TLabel", background=palette["bg"], foreground=palette["muted"])

        for combobox in self._comboboxes(self):
            # The list that drops down is no ttk widget, so the style above never reaches it.
            drop_down = self.tk.eval(f"ttk::combobox::PopdownWindow {combobox}")
            self.tk.call(
                f"{drop_down}.f.l",
                "configure",
                *("-background", palette["input"], "-foreground", palette["fg"]),
                *("-selectbackground", palette["accent"], "-selectforeground", palette["fg"]),
            )
        if hasattr(self, "console"):
            self.console.configure_theme(palette)
        if hasattr(self, "main_tab"):
            self.main_tab.canvas.configure(background=palette["panel"])
        if hasattr(self, "csv_table"):
            self.csv_table.configure_tags(palette)
        if hasattr(self, "thumbnail_browser"):
            self.thumbnail_browser.configure_theme(palette)
        if hasattr(self, "preview_label"):
            self.preview_label.configure(background=palette["panel"], foreground=palette["muted"])
        if hasattr(self, "notes_text"):
            self.notes_text.configure(
                bg=palette["input"],
                fg=palette["fg"],
                insertbackground=palette["fg"],
                selectbackground=palette["accent"],
                selectforeground=palette["fg"],
            )

    def _comboboxes(self, inside: tk.Misc) -> list[ttk.Combobox]:
        found = [inside] if isinstance(inside, ttk.Combobox) else []
        return found + [box for child in inside.winfo_children() for box in self._comboboxes(child)]

    def _build_ui(self) -> None:
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)

        header = ttk.Frame(self, padding=(14, 12, 14, 0))
        header.grid(row=0, column=0, sticky="ew")
        header.grid_columnconfigure(0, weight=1)

        ttk.Label(header, text=APP_TITLE, style="Header.TLabel").grid(row=0, column=0, sticky="w")
        ttk.Label(
            header,
            text=(
                "Review, edit, preview, and apply Qwen rename proposals "
                "with backend-accurate CLI coverage."
            ),
            style="Subheader.TLabel",
        ).grid(row=1, column=0, sticky="w", pady=(2, 8))

        theme_box = ttk.Frame(header)
        theme_box.grid(row=0, column=1, rowspan=2, sticky="e")
        ttk.Radiobutton(theme_box, text="Dark", variable=self.vars["theme"], value="dark").grid(
            row=0, column=0, padx=(0, 8)
        )
        ttk.Radiobutton(theme_box, text="Light", variable=self.vars["theme"], value="light").grid(
            row=0, column=1
        )

        self.notebook = ttk.Notebook(self)
        self.notebook.grid(row=1, column=0, sticky="nsew", padx=14, pady=12)

        self.main_tab = ScrollFrame(self.notebook, padding=12, style="Card.TFrame")
        self.review_tab = ttk.Frame(self.notebook, padding=12, style="Card.TFrame")
        self.advanced_tab = ttk.Frame(self.notebook, padding=12, style="Card.TFrame")
        self.notebook.add(self.main_tab, text="Main")
        self.notebook.add(self.review_tab, text="Review")
        self.notebook.add(self.advanced_tab, text="Advanced")

        self._build_main_tab(self.main_tab.page)
        self._build_review_tab(self.review_tab)
        self._build_advanced_tab(self.advanced_tab)

        bottom = ttk.Frame(self, padding=(14, 0, 14, 14))
        bottom.grid(row=2, column=0, sticky="nsew")
        bottom.grid_columnconfigure(0, weight=1)
        bottom.grid_rowconfigure(3, weight=1)

        actions = ttk.Frame(bottom)
        actions.grid(row=0, column=0, sticky="ew", pady=(0, 8))

        buttons = [
            ("Probe", self.run_probe, "TButton"),
            ("Dry Run → CSV", self.run_dry_run, "Accent.TButton"),
            ("Run and Apply", self.run_apply_now, "Accent.TButton"),
            ("Apply Existing CSV", self.run_apply_csv, "TButton"),
            ("Copy Using Generated Names", self.run_copy_mode, "TButton"),
            ("Undo", self.run_undo, "TButton"),
            ("Stop", self.stop_process, "TButton"),
            ("Open CSV Folder", self.open_csv_folder, "TButton"),
            ("Open Undo Log Folder", self.open_log_folder, "TButton"),
        ]
        self.action_buttons: list[ttk.Button] = []
        for col, (label, command, style_name) in enumerate(buttons):
            button = ttk.Button(actions, text=label, command=command, style=style_name)
            button.grid(row=0, column=col, padx=(0, 8))
            self.action_buttons.append(button)
        self.btn_stop = self.action_buttons[6]
        self.btn_stop.configure(state="disabled")

        self.status_bar_var = tk.StringVar(value="Idle")
        self.csv_dirty_var = tk.StringVar(value="CSV clean")
        self.progress = ttk.Progressbar(bottom, mode="indeterminate")
        self.progress.grid(row=1, column=0, sticky="ew", pady=(0, 8))

        status_bar = ttk.Frame(bottom)
        status_bar.grid(row=2, column=0, sticky="ew", pady=(0, 8))
        status_bar.grid_columnconfigure(0, weight=1)
        ttk.Label(status_bar, textvariable=self.status_bar_var, style="Status.TLabel").grid(
            row=0, column=0, sticky="w"
        )
        ttk.Label(status_bar, textvariable=self.csv_dirty_var, style="Status.TLabel").grid(
            row=0, column=1, sticky="e"
        )

        self.console = LogConsole(bottom, self.palette)
        self.console.grid(row=3, column=0, sticky="nsew")

    def _build_main_tab(self, parent: ttk.Frame) -> None:
        parent.grid_columnconfigure(1, weight=1)

        row = 0
        self._path_row(parent, row, "Input folder", "input_dir", is_file=False)
        row += 1
        self._path_row(
            parent,
            row,
            "Preview CSV",
            "csv_path",
            filetypes=[("CSV", "*.csv"), ("All files", "*.*")],
            is_file=True,
            save=True,
        )
        row += 1
        self._path_row(
            parent,
            row,
            "Apply CSV",
            "apply_csv_path",
            filetypes=[("CSV", "*.csv"), ("All files", "*.*")],
            is_file=True,
        )
        row += 1
        self._path_row(
            parent,
            row,
            "Undo log",
            "rename_log",
            filetypes=[("JSON", "*.json"), ("All files", "*.*")],
            is_file=True,
            save=True,
        )
        row += 1
        self._path_row(
            parent,
            row,
            "Finished captions",
            "checkpoint",
            filetypes=[("Captions", "*.db"), ("All files", "*.*")],
            is_file=True,
            save=True,
        )
        row += 1
        self._path_row(parent, row, "Copy output folder", "output_dir", is_file=False)
        row += 1
        self._path_row(
            parent,
            row,
            "Backend log file",
            "log_file",
            filetypes=[("Log", "*.log"), ("Text", "*.txt"), ("All files", "*.*")],
            is_file=True,
            save=True,
        )
        row += 1

        ttk.Separator(parent, orient="horizontal").grid(
            row=row, column=0, columnspan=3, sticky="ew", pady=12
        )
        row += 1

        ttk.Label(parent, text="Captions from").grid(
            row=row, column=0, sticky="w", pady=4, padx=(0, 12)
        )
        engine_frame = ttk.Frame(parent)
        engine_frame.grid(row=row, column=1, columnspan=2, sticky="ew", pady=4)
        engine_frame.grid_columnconfigure(1, weight=1)
        ttk.Radiobutton(
            engine_frame, text="Model server at", value="server", variable=self.vars["engine"]
        ).grid(row=0, column=0, padx=(0, 6))
        ttk.Entry(engine_frame, textvariable=self.vars["server"]).grid(row=0, column=1, sticky="ew")
        ttk.Label(engine_frame, text="Key (not saved)").grid(row=0, column=2, padx=(12, 6))
        ttk.Entry(engine_frame, width=16, show="\u2022", textvariable=self.server_key).grid(
            row=0, column=3
        )
        ttk.Checkbutton(
            engine_frame,
            text="Allow a server on another computer",
            variable=self.vars["allow_remote_server"],
        ).grid(row=0, column=4, padx=12)
        ttk.Radiobutton(
            engine_frame,
            text="PyTorch, inside Dubframe",
            value="transformers",
            variable=self.vars["engine"],
        ).grid(row=0, column=5)
        row += 1

        self._entry_row(parent, row, "Command to start the server", "start_server")
        row += 1

        ttk.Label(parent, text=f"Model (blank: {DEFAULT_MODEL})").grid(
            row=row, column=0, sticky="w", pady=4, padx=(0, 12)
        )
        self.model_box = ttk.Combobox(parent, textvariable=self.vars["model"])
        self.model_box.grid(row=row, column=1, sticky="ew", pady=4)
        self.btn_models = ttk.Button(parent, text="Find models", command=self.find_models)
        self.btn_models.grid(row=row, column=2, sticky="e", padx=(8, 0), pady=4)
        row += 1

        ttk.Label(parent, text="Quantization (PyTorch)").grid(
            row=row, column=0, sticky="w", pady=4, padx=(0, 12)
        )
        quant_frame = ttk.Frame(parent)
        quant_frame.grid(row=row, column=1, sticky="w", pady=4)
        for idx, value in enumerate(("none", "8bit", "4bit")):
            ttk.Radiobutton(quant_frame, text=value, value=value, variable=self.vars["quant"]).grid(
                row=0, column=idx, padx=(0, 10)
            )
        row += 1

        numeric = ttk.Frame(parent)
        numeric.grid(row=row, column=0, columnspan=3, sticky="ew", pady=(4, 0))
        for i in range(12):
            numeric.grid_columnconfigure(i, weight=1)
        self._mini_entry(numeric, 0, "GPU (PyTorch)", "gpu")
        self._mini_entry(numeric, 2, "Max tokens", "max_new_tokens")
        self._mini_entry(numeric, 4, "Max pixels", "max_pixels")
        self._mini_entry(numeric, 6, "Prefetch", "prefetch")
        self._mini_entry(numeric, 8, "Limit", "limit")
        self._mini_entry(numeric, 10, "Max slug", "max_slug_length")
        row += 1

        self._entry_row(parent, row, "Prompt override", "prompt")
        row += 1

        flags = ttk.Frame(parent)
        flags.grid(row=row, column=0, columnspan=3, sticky="ew", pady=(10, 0))
        ttk.Checkbutton(flags, text="Recursive", variable=self.vars["recursive"]).grid(
            row=0, column=0, padx=(0, 10)
        )
        ttk.Checkbutton(
            flags, text="Include filesize", variable=self.vars["include_filesize"]
        ).grid(row=0, column=1, padx=(0, 10))
        ttk.Checkbutton(
            flags, text="Auto-load CSV after run", variable=self.vars["auto_load_csv"]
        ).grid(row=0, column=2, padx=(0, 10))
        ttk.Checkbutton(
            flags, text="Switch to Review after run", variable=self.vars["auto_open_review"]
        ).grid(row=0, column=3, padx=(0, 10))
        row += 1

        more_flags = ttk.Frame(parent)
        more_flags.grid(row=row, column=0, columnspan=3, sticky="ew", pady=(6, 0))
        ttk.Checkbutton(
            more_flags,
            text="Auto-derive CSV/log paths from input folder",
            variable=self.vars["follow_input_paths"],
        ).grid(row=0, column=0, padx=(0, 12))
        ttk.Checkbutton(
            more_flags,
            text="Copy instead of rename when applying an existing CSV",
            variable=self.vars["copy_mode"],
        ).grid(row=0, column=1, padx=(0, 12))
        ttk.Label(more_flags, text="Verbosity").grid(row=0, column=2, padx=(16, 8))
        verbosity = ttk.Combobox(
            more_flags,
            width=14,
            state="readonly",
            textvariable=self.vars["verbosity"],
            values=["0", "1", "2"],
        )
        verbosity.grid(row=0, column=3, sticky="w")
        for box in (self.model_box, verbosity):
            self.main_tab.keep_value(box)

    def _build_review_tab(self, parent: ttk.Frame) -> None:
        parent.grid_columnconfigure(0, weight=1)
        parent.grid_rowconfigure(2, weight=1)

        toolbar = ttk.Frame(parent)
        toolbar.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        toolbar_buttons = [
            ("Load CSV", self.load_csv_from_dialog),
            ("Reload Current CSV", self.load_csv_from_current_path),
            ("Save CSV", self.save_csv),
            ("Set proposed = original", self.set_selected_proposed_to_original),
            ("Slugify selected caption", self.set_selected_from_caption),
            ("Open image", self.open_selected_image),
            ("Reveal file", self.reveal_selected_file),
            ("Copy proposed name", self.copy_selected_proposed_name),
        ]
        for col, (label, command) in enumerate(toolbar_buttons):
            ttk.Button(toolbar, text=label, command=command).grid(row=0, column=col, padx=(0, 8))

        filters = ttk.Frame(parent)
        filters.grid(row=1, column=0, sticky="ew", pady=(0, 8))
        filters.grid_columnconfigure(5, weight=1)

        ttk.Label(filters, text="Status filter").grid(row=0, column=0, sticky="w", padx=(0, 6))
        self.status_filter_var = tk.StringVar(value="all")
        self.status_filter_combo = ttk.Combobox(
            filters,
            state="readonly",
            width=12,
            textvariable=self.status_filter_var,
            values=["all", *BACKEND_STATUSES],
        )
        self.status_filter_combo.grid(row=0, column=1, sticky="w", padx=(0, 12))
        self.status_filter_combo.bind("<<ComboboxSelected>>", lambda e: self.change_filters())

        ttk.Label(filters, text="Search").grid(row=0, column=2, sticky="w", padx=(0, 6))
        self.search_var = tk.StringVar()
        search_entry = ttk.Entry(filters, textvariable=self.search_var, width=42)
        search_entry.grid(row=0, column=3, sticky="w", padx=(0, 12))
        search_entry.bind("<KeyRelease>", lambda e: self.change_filters())

        self.only_changed_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            filters,
            text="Only changed names",
            variable=self.only_changed_var,
            command=self.change_filters,
        ).grid(row=0, column=4, sticky="w", padx=(0, 12))

        self.stats_var = tk.StringVar(value="0 rows")
        ttk.Label(filters, textvariable=self.stats_var).grid(row=0, column=5, sticky="e")

        split = ttk.Panedwindow(parent, orient="horizontal")
        split.grid(row=2, column=0, sticky="nsew")

        left = ttk.Frame(split, style="Card.TFrame")
        right = ttk.Frame(split, style="Card.TFrame")
        split.add(left, weight=5)
        split.add(right, weight=3)
        # Without these, the wide table takes all the room and hides the box for the new name.
        for side, width in ((left, 640), (right, 460)):
            side.configure(width=width, height=200)
            side.grid_propagate(False)

        left.grid_columnconfigure(0, weight=1)
        left.grid_rowconfigure(0, weight=1)

        review_views = ttk.Notebook(left)
        review_views.grid(row=0, column=0, sticky="nsew")

        table_tab = ttk.Frame(review_views, padding=6, style="Card.TFrame")
        thumbs_tab = ttk.Frame(review_views, padding=6, style="Card.TFrame")
        review_views.add(table_tab, text="Table")
        review_views.add(thumbs_tab, text="Thumbnails")

        table_tab.grid_columnconfigure(0, weight=1)
        table_tab.grid_rowconfigure(0, weight=1)
        thumbs_tab.grid_columnconfigure(0, weight=1)
        thumbs_tab.grid_rowconfigure(0, weight=1)

        self.csv_table = CsvTable(
            table_tab,
            self.palette,
            on_select=self._handle_table_select,
            on_edit=self._handle_table_edit,
        )
        self.csv_table.grid(row=0, column=0, sticky="nsew")

        self.thumbnail_browser = ThumbnailBrowser(
            thumbs_tab,
            self.palette,
            get_photo=self.get_thumbnail_photo,
            on_select=self._handle_thumbnail_select,
        )
        self.thumbnail_browser.grid(row=0, column=0, sticky="nsew")

        right.grid_columnconfigure(0, weight=1)
        right.grid_rowconfigure(1, weight=1)

        meta = ttk.LabelFrame(right, text="Selected row", padding=10)
        meta.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        meta.grid_columnconfigure(1, weight=1)

        self.selected_vars = {
            "source_path": tk.StringVar(value=""),
            "caption": tk.StringVar(value=""),
            "proposed_name": tk.StringVar(value=""),
            "status": tk.StringVar(value=""),
            "dimensions": tk.StringVar(value=""),
            "size_bytes": tk.StringVar(value=""),
        }

        self._readonly_meta_row(meta, 0, "Source", "source_path")
        self._readonly_meta_row(meta, 1, "Caption", "caption")
        ttk.Label(meta, text="Proposed").grid(row=2, column=0, sticky="nw", padx=(0, 8), pady=4)
        self.proposed_entry = ttk.Entry(meta, textvariable=self.selected_vars["proposed_name"])
        self.proposed_entry.grid(row=2, column=1, sticky="ew", pady=4)
        self.proposed_entry.bind("<Return>", lambda e: self.commit_selected_proposed_name())
        self.proposed_entry.bind("<FocusOut>", lambda e: self.keep_typed_name())
        self.proposed_entry.bind(
            "<Escape>", lambda e: self._update_detail_panel(self.selected_index)
        )
        ttk.Button(meta, text="Commit", command=self.commit_selected_proposed_name).grid(
            row=2, column=2, padx=(8, 0), pady=4
        )

        self._readonly_meta_row(meta, 3, "Status", "status")
        self._readonly_meta_row(meta, 4, "Dimensions", "dimensions")
        self._readonly_meta_row(meta, 5, "Bytes", "size_bytes")

        preview_box = ttk.LabelFrame(right, text="Image preview", padding=10)
        preview_box.grid(row=1, column=0, sticky="nsew")
        preview_box.grid_columnconfigure(0, weight=1)
        preview_box.grid_rowconfigure(0, weight=1)

        self.preview_label = tk.Label(
            preview_box,
            text="No image selected",
            justify="center",
            anchor="center",
            bg=self.palette["panel"],
            fg=self.palette["muted"],
        )
        self.preview_label.grid(row=0, column=0, sticky="nsew")

    def _build_advanced_tab(self, parent: ttk.Frame) -> None:
        parent.grid_columnconfigure(0, weight=1)
        parent.grid_rowconfigure(0, weight=1)

        self.notes_text = tk.Text(parent, height=26, wrap="word", relief="flat", borderwidth=0)
        self.notes_text.grid(row=0, column=0, sticky="nsew")
        self.notes_text.insert(
            "1.0",
            "Backend alignment\n\n"
            "• This window runs the dubframe command and shares its CSV fields and defaults.\n"
            "• Current backend statuses are: ready, same-name, error.\n"
            "• Exposed backend options now include prefetch, log-file, "
            "and verbosity levels 0/1/2.\n\n"
            "Workflow\n\n"
            "1. Dry Run → CSV to caption images and write proposals.csv.\n"
            "2. Review or edit proposed_name in Table or Thumbnail view.\n"
            "3. Save CSV.\n"
            "4. Apply Existing CSV or Run and Apply.\n\n"
            "Path behavior\n\n"
            "• Preview CSV now follows the input folder root by default.\n"
            "• The undo log and output folder can follow the input folder too.\n"
            "• The undo log keeps every run. Undo reverses the latest one, and pressing it "
            "again reverses the one before.\n\n"
            "Practical notes\n\n"
            "• A model server, such as TabbyAPI or llama.cpp, needs a vision model.\n"
            "• Probe checks that the server answers and can see pictures.\n"
            "• Find models lists what the server has. Each run can use another one.\n"
            "• Prefetch reads photos ahead while the model is busy.\n"
            "• If VRAM gets tight, reduce max pixels before anything else.\n"
            "• Slugify selected caption uses python-slugify when available "
            "so manual edits stay close to backend naming.\n",
        )
        self.notes_text.configure(state="disabled")
        self._apply_theme(self.vars["theme"].get())

    def _path_row(
        self,
        parent: ttk.Frame,
        row: int,
        label: str,
        var_name: str,
        *,
        filetypes=None,
        is_file: bool,
        save: bool = False,
    ) -> None:
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", pady=4, padx=(0, 12))
        entry = ttk.Entry(parent, textvariable=self.vars[var_name])
        entry.grid(row=row, column=1, sticky="ew", pady=4)
        ttk.Button(
            parent,
            text="Browse",
            command=lambda: self.browse_path(
                var_name, filetypes=filetypes, is_file=is_file, save=save
            ),
        ).grid(row=row, column=2, sticky="e", padx=(8, 0), pady=4)

    def _entry_row(self, parent: ttk.Frame, row: int, label: str, var_name: str) -> None:
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", pady=4, padx=(0, 12))
        ttk.Entry(parent, textvariable=self.vars[var_name]).grid(
            row=row, column=1, sticky="ew", pady=4
        )

    def _mini_entry(self, parent: ttk.Frame, col: int, label: str, var_name: str) -> None:
        ttk.Label(parent, text=label).grid(row=0, column=col, sticky="w", padx=(0, 6), pady=4)
        ttk.Entry(parent, width=10, textvariable=self.vars[var_name]).grid(
            row=0, column=col + 1, sticky="ew", padx=(0, 14), pady=4
        )

    def _readonly_meta_row(self, parent: ttk.Frame, row: int, label: str, key: str) -> None:
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="nw", padx=(0, 8), pady=4)
        ttk.Label(
            parent, textvariable=self.selected_vars[key], wraplength=420, justify="left"
        ).grid(row=row, column=1, columnspan=2, sticky="w", pady=4)

    def browse_path(
        self, var_name: str, *, filetypes=None, is_file: bool, save: bool = False
    ) -> None:
        current = normalize_path(self.vars[var_name].get().strip())
        initial_dir = str(Path(current).parent) if current else str(Path.cwd())

        if is_file:
            if save:
                selected = filedialog.asksaveasfilename(initialdir=initial_dir, filetypes=filetypes)
            else:
                selected = filedialog.askopenfilename(initialdir=initial_dir, filetypes=filetypes)
        else:
            selected = filedialog.askdirectory(initialdir=current or initial_dir)

        if selected:
            self.vars[var_name].set(selected)

    def _refresh_derived_paths(self, *, force: bool) -> None:
        if not self.vars["follow_input_paths"].get():
            return
        input_dir = Path(self.vars["input_dir"].get().strip() or ".").expanduser()
        targets = {
            "csv_path": str(input_dir / "proposals.csv"),
            "rename_log": str(input_dir / "rename_log.json"),
            "output_dir": str(input_dir / "renamed_output"),
        }
        for key, target in targets.items():
            current = normalize_path(self.vars[key].get().strip())
            previous_auto = self._auto_paths.get(key, "")
            should_update = force or key == "csv_path" or not current or current == previous_auto
            if should_update:
                self.vars[key].set(target)
            self._auto_paths[key] = target

    def append_system_log(self, text: str) -> None:
        self.console.write_events([("system", text)])

    def set_csv_dirty(self, dirty: bool) -> None:
        self.dirty_csv = dirty
        if dirty:
            self.edits += 1
        self.csv_dirty_var.set("CSV has unsaved edits" if dirty else "CSV clean")

    def set_busy(self, busy: bool, status: str = "") -> None:
        self.status_bar_var.set(status or ("Running" if busy else "Idle"))
        if busy:
            self.progress.start(10)
            self.btn_stop.configure(state="normal")
        else:
            self.progress.stop()
            self.btn_stop.configure(state="disabled")

        for button in self.action_buttons:
            if button is self.btn_stop:
                continue
            button.configure(state="disabled" if busy else "normal")

    def validate_paths(self, *, require_input: bool) -> bool:
        if require_input:
            input_dir = Path(self.vars["input_dir"].get().strip())
            if not input_dir.is_dir():
                messagebox.showerror(
                    "Missing input folder", f"Input folder not found:\n{input_dir}"
                )
                return False
        return self.validate_numeric_settings()

    def validate_numeric_settings(self) -> bool:
        checks = [
            ("max_new_tokens", "Max tokens", 1, int(BACKEND_DEFAULT_MAX_TOKENS)),
            ("max_pixels", "Max pixels", 1, int(BACKEND_DEFAULT_MAX_PIXELS)),
            ("gpu", "GPU", 0, int(BACKEND_DEFAULT_GPU)),
            ("prefetch", "Prefetch", 1, int(BACKEND_DEFAULT_PREFETCH)),
            ("limit", "Limit", 0, int(BACKEND_DEFAULT_LIMIT)),
            ("max_slug_length", "Max slug length", 1, int(BACKEND_DEFAULT_MAX_SLUG)),
            ("verbosity", "Verbosity", 0, 0),
        ]
        for key, label, minimum, _default in checks:
            raw = self.vars[key].get()
            try:
                value = int(str(raw).strip())
            except Exception:
                messagebox.showerror("Invalid value", f"{label} must be an integer.")
                return False
            if value < minimum:
                messagebox.showerror("Invalid value", f"{label} must be at least {minimum}.")
                return False
            self.vars[key].set(str(value if key != "verbosity" else min(value, 2)))
        return True

    def build_common_args(self) -> list[str]:
        args = [*COMMAND]

        def add_path(flag: str, key: str) -> None:
            value = self.vars[key].get().strip()
            if value:
                args.extend([flag, value])

        add_path("--input", "input_dir")
        add_path("--csv", "csv_path")
        add_path("--rename-log", "rename_log")
        add_path("--checkpoint", "checkpoint")
        add_path("--log-file", "log_file")
        # Always told, so that copies made earlier aren't taken for new photos.
        add_path("--output-dir", "output_dir")

        args += self.engine_args()
        prompt = self.vars["prompt"].get().strip()
        if prompt:
            args += ["--prompt", prompt]

        args += [
            "--max-new-tokens",
            self.vars["max_new_tokens"].get().strip() or BACKEND_DEFAULT_MAX_TOKENS,
        ]
        args += [
            "--max-pixels",
            self.vars["max_pixels"].get().strip() or BACKEND_DEFAULT_MAX_PIXELS,
        ]
        args += ["--prefetch", self.vars["prefetch"].get().strip() or BACKEND_DEFAULT_PREFETCH]
        args += ["--limit", self.vars["limit"].get().strip() or BACKEND_DEFAULT_LIMIT]
        args += [
            "--max-slug-length",
            self.vars["max_slug_length"].get().strip() or BACKEND_DEFAULT_MAX_SLUG,
        ]

        if self.vars["recursive"].get():
            args.append("--recursive")
        if self.vars["include_filesize"].get():
            args.append("--include-filesize")

        verbosity = safe_int(self.vars["verbosity"].get(), default=0, minimum=0)
        args.extend(["-v"] * min(verbosity, 2))
        return args

    def engine_args(self) -> list[str]:
        """The engine's own options. Only those that belong to the chosen one are accepted."""
        value = {name: str(var.get()).strip() for name, var in self.vars.items()}
        args = ["--engine", value["engine"]]
        if value["model"]:
            args += ["--model", value["model"]]
        if value["engine"] == "transformers":
            args += ["--quant", value["quant"] or BACKEND_DEFAULT_QUANT]
            args += ["--gpu", value["gpu"] or BACKEND_DEFAULT_GPU]
            return args
        args += ["--server", value["server"] or DEFAULT_SERVER]
        if value["start_server"]:
            args += ["--start-server", value["start_server"]]
        if self.vars["allow_remote_server"].get():
            args.append("--allow-remote-server")
        return args

    def command_environment(self) -> dict[str, str]:
        """The key goes this way, so it never shows in a command line, a log or a record."""
        key = self.server_key.get().strip()
        environment = {**os.environ, shutdown.WATCH_INPUT: "1"}
        return {**environment, KEY_VARIABLE: key} if key else environment

    def prepare_rename_log_for_write(self) -> Path:
        configured = self.vars["rename_log"].get().strip()
        base = (
            Path(configured)
            if configured
            else Path(self.vars["input_dir"].get().strip() or ".") / "rename_log.json"
        )
        chosen = base.expanduser()
        chosen.parent.mkdir(parents=True, exist_ok=True)
        self.vars["rename_log"].set(str(chosen))
        return chosen

    def launch_command(self, args: list[str], status: str) -> None:
        if self.proc is not None:
            messagebox.showwarning("Busy", "Another command is already running.")
            return

        self.last_launch = (args, status)
        self.edits_at_launch = self.edits
        self.run_writes_csv = "--input" in args
        self.save_config()
        self.console.clear()
        pretty = " ".join(shlex.quote(part) for part in args)
        self.console.write_events([("system", f"$ {pretty}\n\n")])
        self.set_busy(True, status)

        environment = self.command_environment()

        def worker() -> None:
            try:
                creationflags = 0
                popen_kwargs: dict[str, object] = {}
                if os.name == "nt":
                    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(
                        subprocess, "CREATE_NEW_PROCESS_GROUP", 0
                    )
                else:
                    popen_kwargs["start_new_session"] = True

                self.proc = subprocess.Popen(
                    args,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    encoding="utf-8",
                    errors="replace",
                    bufsize=1,
                    creationflags=creationflags,
                    env=environment,
                    **popen_kwargs,
                )

                assert self.proc.stdout is not None
                assert self.proc.stderr is not None

                def pump(stream, tag: str) -> None:
                    for line in stream:
                        self.output_queue.put((tag, line))

                t_out = threading.Thread(
                    target=pump, args=(self.proc.stdout, "stdout"), daemon=True
                )
                t_err = threading.Thread(
                    target=pump, args=(self.proc.stderr, "stderr"), daemon=True
                )
                t_out.start()
                t_err.start()

                rc = self.proc.wait()
                self.proc.stdin.close()
                t_out.join(timeout=0.5)
                t_err.join(timeout=0.5)
                self.output_queue.put(("done", str(rc)))
            except Exception as exc:
                self.output_queue.put(("system", f"[gui-error] {exc}\n"))
                self.output_queue.put(("done", "999"))

        self.worker = threading.Thread(target=worker, daemon=True)
        self.worker.start()

    def _drain_output_queue(self) -> None:
        events: list[tuple[str, str]] = []
        done_code: int | None = None
        try:
            while True:
                tag, payload = self.output_queue.get_nowait()
                if tag == "done":
                    done_code = int(payload)
                elif tag == "models":
                    self._show_models(payload)
                else:
                    events.append((tag, payload))
        except queue.Empty:
            pass

        if events:
            self.console.write_events(events)

        if done_code is not None:
            self.proc = None
            self.set_busy(False, f"Finished with exit code {done_code}")
            self.console.write_events([("system", f"\n[process exited with code {done_code}]\n")])
            self._after_process_done(done_code)

        self.after(90, self._drain_output_queue)

    def find_models(self) -> None:
        """Fill the model box with what the server has. Nothing is loaded."""
        if self.vars["engine"].get() != "server":
            self.status_bar_var.set(
                "PyTorch has no list. Type the name of a model on Hugging Face, or leave it blank"
            )
            return
        try:
            server = ModelServer(
                self.vars["server"].get().strip() or DEFAULT_SERVER,
                allow_remote=self.vars["allow_remote_server"].get(),
                key=self.server_key.get().strip() or None,
            )
        except EngineError as exc:
            self._show_models(exc)
            return
        self.btn_models.configure(state="disabled")
        self.status_bar_var.set(f"Asking {server.address.shown} for its models")

        def look() -> None:
            try:
                found = look_up(server, patience=LOOK_UP_SECONDS)
            except EngineError as exc:
                found = exc
            except Exception as exc:
                found = EngineError(f"The server's models can't be read ({exc})")
            self.output_queue.put(("models", found))

        threading.Thread(target=look, daemon=True).start()

    def _show_models(self, found: Listing | EngineError) -> None:
        self.btn_models.configure(state="normal")
        if isinstance(found, EngineError):
            self.model_box.configure(values=[])
            self.status_bar_var.set("The server's models weren't found. The console says why")
            self.append_system_log(f"{found}.\n")
            return
        names = [offer.name for offer in found.offers if offer.sees is not False]
        self.model_box.configure(values=names)
        lines = [f"{len(names)} of the server's models can be used:"] + [f"  {n}" for n in names]
        if hidden := [offer.name for offer in found.offers if offer.sees is False]:
            lines.append(f"Left out, because they can't see photos: {', '.join(hidden)}")
        if found.loaded:
            lines.append(f"Loaded now: {found.loaded.name}")
        if found.note:
            lines.append(f"{found.note}.")
        self.append_system_log("\n".join(lines) + "\n")
        self.status_bar_var.set(
            f"Pick a model from the list, or leave it blank. Found: {len(names)}"
        )

    def ask_to_replace_the_model(self) -> None:
        """Run the last command again with leave to unload the model that is in the way."""
        args, status = self.last_launch
        if messagebox.askyesno(
            "Another model is loaded",
            "The server has another model loaded, which another program may be using. The "
            "console says which one.\n\n"
            f"Unload it and load {self.model_of(args)} instead?",
        ):
            self.launch_command([*args, "--replace-model"], status)

    @staticmethod
    def model_of(args: list[str]) -> str:
        return args[args.index("--model") + 1] if "--model" in args else DEFAULT_MODEL

    def _after_process_done(self, rc: int) -> None:
        if rc == MODEL_IN_USE:
            self.ask_to_replace_the_model()
            return
        if rc != 0 or not self.run_writes_csv:
            return
        self.keep_typed_name()
        if self.edits != self.edits_at_launch:
            self.status_bar_var.set(
                "The new CSV wasn't loaded, so your edits stay. Save them, then press Load CSV"
            )
            return
        csv_path_value = self.vars["csv_path"].get().strip()
        csv_path = Path(csv_path_value) if csv_path_value else None
        if csv_path and csv_path.is_file() and self.vars["auto_load_csv"].get():
            self.load_csv(csv_path)
            if self.vars["auto_open_review"].get():
                self.notebook.select(self.review_tab)

    def run_probe(self) -> None:
        if not self.validate_paths(require_input=False):
            return
        args = [*COMMAND, "--probe", *self.engine_args()]
        self.launch_command(args, "Running probe")

    def run_dry_run(self) -> None:
        if not self.validate_paths(require_input=True):
            return
        if not self.settle_edits("making a new preview"):
            return
        self._refresh_derived_paths(force=False)
        args = self.build_common_args()
        self.launch_command(args, "Running dry-run")

    def run_apply_now(self) -> None:
        if not self.validate_paths(require_input=True):
            return
        if not messagebox.askyesno(
            "Confirm rename", "This will caption and rename files immediately. Continue?"
        ):
            return
        if not self.settle_edits("making new names"):
            return
        self.prepare_rename_log_for_write()
        args = self.build_common_args() + ["--apply"]
        self.launch_command(args, "Captioning and renaming")

    def run_apply_csv(self) -> None:
        self.keep_typed_name()
        chosen = self.vars["apply_csv_path"].get().strip() or self.vars["csv_path"].get().strip()
        # Edits to one CSV are no reason to touch another one that was chosen here.
        if self.dirty_csv and same_path(chosen, self.loaded_csv or chosen):
            if not messagebox.askyesno(
                "Unsaved edits", "The CSV has unsaved edits. Save it first?"
            ):
                return
            if not self.save_csv():
                return

        if not self.validate_paths(require_input=False):
            return

        apply_csv = self.vars["apply_csv_path"].get().strip() or self.vars["csv_path"].get().strip()
        if not apply_csv:
            messagebox.showerror("Missing CSV", "Choose an Apply CSV path first.")
            return
        apply_csv_path = Path(apply_csv)
        if not apply_csv_path.is_file():
            messagebox.showerror("Missing CSV", f"CSV not found:\n{apply_csv_path}")
            return

        rename_log = self.prepare_rename_log_for_write()
        args = [
            *COMMAND,
            "--apply-csv",
            str(apply_csv_path),
            "--rename-log",
            str(rename_log),
        ]

        log_file = self.vars["log_file"].get().strip()
        if log_file:
            args += ["--log-file", log_file]

        verbosity = safe_int(self.vars["verbosity"].get(), default=0, minimum=0)
        args.extend(["-v"] * min(verbosity, 2))

        if self.vars["copy_mode"].get():
            output_dir = self.vars["output_dir"].get().strip()
            if not output_dir:
                messagebox.showerror(
                    "Missing output folder", "Copy mode is enabled but no output folder is set."
                )
                return
            args += ["--copy", "--output-dir", output_dir]

        try:
            checked = check_csv(
                apply_csv_path, Path(output_dir) if self.vars["copy_mode"].get() else None
            )
        except CsvError as exc:
            messagebox.showerror("CSV can't be used", f"{exc}.\n\nNo photo was changed.")
            return
        if checked.problems:
            if not self.ask_to_skip_bad_rows(checked):
                return
            args.append("--skip-bad-rows")

        self.launch_command(args, "Applying CSV")

    def ask_to_skip_bad_rows(self, checked: CheckedCsv) -> bool:
        """List what is wrong with a CSV. Returns whether to go on with its other rows."""
        lines = [f"Row {number}: {problem}" for number, problem in checked.problems]
        self.console.clear()
        self.console.write_events([("stderr", "\n".join(lines) + "\n")])
        self.status_bar_var.set(f"No photo was changed. Rows to fix: {checked.bad_rows}")
        shown = lines[:MOST_PROBLEMS_SHOWN]
        if len(lines) > len(shown):
            shown.append(f"... and {len(lines) - len(shown)} more, listed in the console")
        listing = "\n".join(shown)
        if not checked.ready:
            messagebox.showerror("Rows to fix", f"{listing}\n\nNo photo was changed.")
            return False
        return messagebox.askyesno(
            "Rows to fix",
            f"{listing}\n\nNo photo was changed. Leave these rows out and apply the other "
            f"{len(checked.ready)}? Choose No to fix them first.",
            icon="warning",
            default="no",
        )

    def run_copy_mode(self) -> None:
        if not self.validate_paths(require_input=True):
            return
        output_dir = self.vars["output_dir"].get().strip()
        if not output_dir:
            messagebox.showerror("Missing output folder", "Set a Copy output folder first.")
            return
        if not self.settle_edits("making new names"):
            return
        self.prepare_rename_log_for_write()
        args = [*self.build_common_args(), "--copy"]
        self.launch_command(args, "Copying with generated names")

    def run_undo(self) -> None:
        if not self.validate_paths(require_input=False):
            return
        rename_log = self.vars["rename_log"].get().strip()
        if not rename_log:
            messagebox.showerror("Missing undo log", "Set the Undo log path first.")
            return
        rename_log_path = Path(rename_log)
        if not journal.exists(rename_log_path):
            messagebox.showerror("Missing undo log", f"Undo log not found:\n{rename_log_path}")
            return
        if not messagebox.askyesno("Confirm undo", "Undo the latest run in this undo log?"):
            return
        args = [*COMMAND, "--undo", str(rename_log_path)]
        log_file = self.vars["log_file"].get().strip()
        if log_file:
            args += ["--log-file", log_file]
        verbosity = safe_int(self.vars["verbosity"].get(), default=0, minimum=0)
        args.extend(["-v"] * min(verbosity, 2))
        self.launch_command(args, "Undoing renames")

    def stop_process(self) -> None:
        if self.proc is None:
            return
        try:
            self.console.write_events([("system", "\n[stop requested]\n")])
            self.proc.stdin.close()  # the command watches for this
        except Exception:
            try:
                self.proc.terminate()
            except Exception:
                pass
        # Long enough for a server that Dubframe started to be stopped too.
        self.after(5000, self._force_kill, self.proc)

    def _force_kill(self, stopped: subprocess.Popen) -> None:
        """End the command that was asked to stop, and never one that was started since."""
        if stopped.poll() is None:
            try:
                self.console.write_events([("system", "[force kill]\n")])
                stopped.kill()
            except Exception:
                pass

    def load_csv_from_dialog(self) -> None:
        initial = self.vars["csv_path"].get().strip()
        path = filedialog.askopenfilename(
            initialdir=str(Path(initial).parent if initial else Path.cwd()),
            filetypes=[("CSV", "*.csv"), ("All files", "*.*")],
        )
        if path and self.settle_edits("loading another CSV"):
            self.vars["csv_path"].set(path)
            self.load_csv(Path(path))

    def load_csv_from_current_path(self) -> None:
        path = Path(self.vars["csv_path"].get().strip())
        if not path.is_file():
            messagebox.showerror("Missing CSV", f"CSV not found:\n{path}")
            return
        if self.settle_edits("loading the CSV again"):
            self.load_csv(path)

    def load_csv(self, path: Path) -> None:
        try:
            read_csv(path)  # explains what is wrong with a file that can't be used
            contents = path.read_bytes()
            reader = csv.DictReader(io.StringIO(contents.decode(CSV_ENCODING), newline=""))
            fieldnames = [name.strip() for name in reader.fieldnames or []]
            reader.fieldnames = fieldnames
            missing = [name for name in BACKEND_CSV_COLUMNS if name not in fieldnames]
            if missing:
                raise CsvError(f"{path} has no column named {', '.join(missing)}")
            rows = []
            for raw in reader:
                # Columns that someone added are kept too, so saving doesn't drop them.
                row = {name: raw.get(name) or "" for name in fieldnames}
                row["status"] = row["status"].strip().lower()
                rows.append(row)
        except (OSError, ValueError, csv.Error, CsvError) as exc:
            messagebox.showerror("CSV load failed", f"Could not load CSV:\n{exc}")
            return

        self.csv_table.close_editor(commit=False)
        self.selected_index = self.shown_index = None
        self.csv_rows = rows
        self.csv_fields = fieldnames
        self.loaded_csv = path
        self.loaded_digest = hashlib.sha256(contents).hexdigest()
        self.vars["apply_csv_path"].set(str(path))
        self.vars["csv_path"].set(str(path))
        self.set_csv_dirty(False)
        self._refresh_status_filter_values()
        self.apply_review_filters()
        self.status_bar_var.set(f"Loaded CSV: {path}")

    def save_csv(self) -> bool:
        self.keep_typed_name()
        if self.loaded_csv is None:
            messagebox.showerror("Nothing to save", "Load a CSV first.")
            return False
        path = self.loaded_csv
        wanted = self.vars["csv_path"].get().strip()
        if wanted and not same_path(wanted, path):
            # The path follows the input folder, so it can point at another folder's CSV by now.
            answer = messagebox.askyesnocancel(
                "Save where?",
                f"These rows came from\n{path}\n\nSave them there? No saves them as\n{wanted}",
            )
            if answer is None:
                return False
            if not answer:
                path = Path(wanted).expanduser()

        text = io.StringIO(newline="")
        writer = csv.DictWriter(text, fieldnames=self.csv_fields)
        writer.writeheader()
        writer.writerows(self.csv_rows)
        contents = text.getvalue().encode(CSV_ENCODING)
        try:
            unchanged = (
                same_path(path, self.loaded_csv)
                and path.exists()
                and hashlib.sha256(path.read_bytes()).hexdigest() == self.loaded_digest
            )
            # A file that another program or run wrote meanwhile is kept beside the new one.
            kept = replace_file(path, contents, keep=not unchanged)
        except OSError as exc:
            messagebox.showerror(
                "CSV save failed",
                f"Could not save CSV:\n{exc}\n\nIs it open in another program? "
                "Your edits are still here.",
            )
            return False
        self.loaded_csv = path
        self.loaded_digest = hashlib.sha256(contents).hexdigest()
        self.vars["apply_csv_path"].set(str(path))
        self.set_csv_dirty(False)
        also = f". The CSV that was there is now {kept.name}" if kept else ""
        self.status_bar_var.set(f"Saved CSV: {path}{also}")
        return True

    def _refresh_status_filter_values(self) -> None:
        discovered = {
            str(row.get("status", "")).strip().lower()
            for row in self.csv_rows
            if row.get("status", "")
        }
        values = ["all", *BACKEND_STATUSES, *sorted(discovered.difference(BACKEND_STATUSES))]
        self.status_filter_combo.configure(values=values)
        if self.status_filter_var.get() not in values:
            self.status_filter_var.set("all")

    def change_filters(self) -> None:
        self.keep_typed_name()
        self.apply_review_filters()

    def apply_review_filters(self) -> None:
        search = self.search_var.get().strip().lower()
        status_filter = self.status_filter_var.get().strip().lower()
        only_changed = self.only_changed_var.get()

        filtered: list[int] = []
        ready_count = 0
        error_count = 0
        same_name_count = 0

        for idx, row in enumerate(self.csv_rows):
            status = str(row.get("status", "")).strip().lower()
            source_path = row.get("source_path", "")
            caption = row.get("caption", "")
            proposed_name = row.get("proposed_name", "")

            if status == "ready":
                ready_count += 1
            elif status == "error":
                error_count += 1
            elif status == "same-name":
                same_name_count += 1

            if status_filter != "all" and status != status_filter:
                continue
            if only_changed and not row_changed(row):
                continue
            if search:
                haystack = " ".join([source_path, caption, proposed_name, status]).lower()
                if search not in haystack:
                    continue
            filtered.append(idx)

        if self.selected_index is not None and self.selected_index not in filtered:
            self.selected_index = filtered[0] if filtered else None

        self.filtered_indices = filtered
        self.csv_table.set_rows(self.csv_rows, filtered, selected_index=self.selected_index)
        self.thumbnail_browser.set_rows(self.csv_rows, filtered, selected_index=self.selected_index)

        if self.selected_index is None and filtered:
            self.select_row(filtered[0], source="filters")
        elif self.selected_index is not None:
            self.select_row(self.selected_index, source="filters")
        else:
            self._clear_selection()

        self.stats_var.set(
            f"{len(filtered)} shown | {len(self.csv_rows)} total | {ready_count} ready | "
            f"{same_name_count} same-name | {error_count} errors"
        )

    def _handle_table_select(self, index: int | None) -> None:
        self.select_row(index, source="table")

    def _handle_thumbnail_select(self, index: int | None) -> None:
        self.select_row(index, source="thumbnail")

    def select_row(self, index: int | None, *, source: str) -> None:
        if self._syncing_selection:
            return
        if index != self.selected_index:
            self.keep_typed_name()
        self._syncing_selection = True
        try:
            self.selected_index = index
            if source != "table":
                self.csv_table.select_index(index)
            self.thumbnail_browser.select_index(index)
            self._update_detail_panel(index)
        finally:
            self._syncing_selection = False

    def _clear_selection(self) -> None:
        self.selected_index = None
        self.csv_table.select_index(None)
        self.thumbnail_browser.select_index(None)
        self._update_detail_panel(None)

    def _update_detail_panel(self, index: int | None) -> None:
        self.shown_index = index
        if index is None or index >= len(self.csv_rows):
            for var in self.selected_vars.values():
                var.set("")
            self.preview_label.configure(text="No image selected", image="")
            return

        row = self.csv_rows[index]
        self.selected_vars["source_path"].set(row.get("source_path", ""))
        self.selected_vars["caption"].set(row.get("caption", ""))
        self.selected_vars["proposed_name"].set(row.get("proposed_name", ""))
        self.selected_vars["status"].set(row.get("status", ""))
        dims = (
            f"{row.get('width', '')} x {row.get('height', '')}"
            if row.get("width") and row.get("height")
            else ""
        )
        self.selected_vars["dimensions"].set(dims)
        self.selected_vars["size_bytes"].set(human_bytes(row.get("size_bytes", "")))

        path = Path(row.get("source_path", ""))
        photo = self.get_preview_photo(path)
        if photo is not None:
            self.preview_label.configure(image=photo, text="")
            self.preview_label.image = photo
        else:
            self.preview_label.configure(image="", text="Preview unavailable")
            self.preview_label.image = None

    def _handle_table_edit(self, index: int, new_value: str) -> None:
        if index >= len(self.csv_rows):
            return
        self.csv_rows[index]["proposed_name"] = new_value
        self.set_csv_dirty(True)
        self.apply_review_filters()
        self.select_row(index, source="table")

    def commit_selected_proposed_name(self) -> None:
        if self.selected_index is None:
            return
        self.keep_typed_name()
        self.apply_review_filters()
        self.select_row(self.selected_index, source="detail")

    def keep_typed_name(self) -> None:
        """Count a name that was typed but not confirmed as an edit, instead of losing it."""
        self.csv_table.close_editor(commit=True)
        index = self.shown_index
        if index is None or index >= len(self.csv_rows):
            return
        typed = self.selected_vars["proposed_name"].get().strip()
        if typed != self.csv_rows[index].get("proposed_name", "").strip():
            self.csv_rows[index]["proposed_name"] = typed
            self.csv_table.show_name(index, typed)
            self.set_csv_dirty(True)

    def settle_edits(self, before: str) -> bool:
        """Ask what to do with unsaved edits. Returns whether to go on."""
        self.keep_typed_name()
        if not self.dirty_csv:
            return True
        answer = messagebox.askyesnocancel(
            "Unsaved edits",
            f"Save the names you edited before {before}?\n\nNo loses them. Cancel changes nothing.",
            icon="warning",
        )
        if answer is None:
            return False
        return self.save_csv() if answer else True

    def set_selected_proposed_to_original(self) -> None:
        if self.selected_index is None:
            return
        row = self.csv_rows[self.selected_index]
        row["proposed_name"] = Path(row.get("source_path", "")).name
        self.set_csv_dirty(True)
        self.apply_review_filters()
        self.select_row(self.selected_index, source="detail")

    def set_selected_from_caption(self) -> None:
        if self.selected_index is None:
            return
        row = self.csv_rows[self.selected_index]
        caption = row.get("caption", "")
        ext = Path(row.get("source_path", "")).suffix
        max_slug = safe_int(
            self.vars["max_slug_length"].get(), default=int(BACKEND_DEFAULT_MAX_SLUG), minimum=1
        )
        slug = build_slug(caption, max_slug)
        if row.get("width") and row.get("height"):
            slug = f"{slug}__{row.get('width')}x{row.get('height')}"
        row["proposed_name"] = f"{slug}{ext}" if ext else slug
        self.set_csv_dirty(True)
        self.apply_review_filters()
        self.select_row(self.selected_index, source="detail")

    def copy_selected_proposed_name(self) -> None:
        if self.selected_index is None:
            return
        self.keep_typed_name()
        self.clipboard_clear()
        self.clipboard_append(self.csv_rows[self.selected_index].get("proposed_name", ""))
        self.status_bar_var.set("Copied proposed name to clipboard")

    def open_selected_image(self) -> None:
        if self.selected_index is None:
            return
        path = Path(self.csv_rows[self.selected_index].get("source_path", ""))
        if not path.is_file():
            messagebox.showerror("Missing file", f"Image not found:\n{path}")
            return
        open_in_system(path)

    def reveal_selected_file(self) -> None:
        if self.selected_index is None:
            return
        path = Path(self.csv_rows[self.selected_index].get("source_path", ""))
        if not path.exists():
            messagebox.showerror("Missing file", f"File not found:\n{path}")
            return
        if os.name == "nt":
            subprocess.Popen(["explorer", "/select,", str(path)])
        elif sys.platform == "darwin":
            subprocess.Popen(["open", "-R", str(path)])
        else:
            open_in_system(path.parent)

    def _get_cached_photo(
        self,
        cache: OrderedDict[tuple[str, int], object],
        *,
        cache_limit: int,
        path: Path,
        max_size: tuple[int, int],
    ):
        if Image is None or ImageTk is None:
            return None
        if not path.is_file():
            return None
        try:
            cache_key = (
                f"{path.resolve()}::{path.stat().st_mtime_ns}",
                max_size[0] * 10_000 + max_size[1],
            )
        except Exception:
            return None

        existing = cache.get(cache_key)
        if existing is not None:
            cache.move_to_end(cache_key)
            return existing

        try:
            with Image.open(path) as img:
                img = ImageOps.exif_transpose(img)
                img = img.convert("RGB")
                img.thumbnail(max_size, Image.Resampling.LANCZOS)
                photo = ImageTk.PhotoImage(img.copy())
        except Exception:
            return None

        cache[cache_key] = photo
        cache.move_to_end(cache_key)
        while len(cache) > cache_limit:
            cache.popitem(last=False)
        return photo

    def get_thumbnail_photo(self, path: Path, max_size: tuple[int, int]):
        return self._get_cached_photo(
            self._thumb_cache, cache_limit=THUMBNAIL_CACHE_LIMIT, path=path, max_size=max_size
        )

    def get_preview_photo(self, path: Path):
        return self._get_cached_photo(
            self._preview_cache, cache_limit=PREVIEW_CACHE_LIMIT, path=path, max_size=PREVIEW_SIZE
        )

    def open_csv_folder(self) -> None:
        target = Path(self.vars["csv_path"].get().strip())
        folder = target.parent if target.suffix else target
        self._open_folder(folder)

    def open_log_folder(self) -> None:
        target = Path(self.vars["rename_log"].get().strip())
        folder = target.parent if target.suffix else target
        self._open_folder(folder)

    def _open_folder(self, path: Path) -> None:
        folder = path.expanduser().resolve()
        if not folder.exists():
            messagebox.showerror("Folder not found", f"Path does not exist:\n{folder}")
            return
        open_in_system(folder)

    def config_path(self) -> Path:
        return settings_folder() / CONFIG_FILE

    def save_config(self) -> None:
        data = {name: var.get() for name, var in self.vars.items()}
        try:
            path = self.config_path()
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        except Exception as exc:
            self.append_system_log(f"[warning] failed to save config: {exc}\n")

    def load_config(self) -> None:
        path = self.config_path()
        if not path.is_file():
            # The old scripts kept their settings beside themselves. Start from those once.
            path = Path.cwd() / OLD_CONFIG_FILE
        if not path.is_file():
            return
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            for name, value in data.items():
                if name in self.vars:
                    self.vars[name].set(value)
            if "engine" not in data:
                # Saved before there were model servers, which know no Hugging Face names.
                self.vars["model"].set("")
                self.vars["max_new_tokens"].set(BACKEND_DEFAULT_MAX_TOKENS)
            if Path(self.vars["checkpoint"].get()).name == OLD_CAPTIONS_FILE:
                self.vars["checkpoint"].set(str(default_captions_path()))
            self._apply_theme(self.vars["theme"].get())
            self._refresh_derived_paths(force=False)
        except Exception as exc:
            self.append_system_log(f"[warning] failed to load config: {exc}\n")

    def on_close(self) -> None:
        if not self.settle_edits("closing"):
            return
        if self.proc is not None:
            if not messagebox.askyesno(
                "Process running", "A process is still running. Close anyway?"
            ):
                return
            try:
                self.stop_process()
            except Exception:
                pass
        self.save_config()
        self.destroy()


def main() -> None:
    app = App()
    app.mainloop()
