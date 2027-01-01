"""Draw Dubframe's logo files in assets/brand.

Every drawing comes from the one table below, so the picture in the title bar, the taskbar and the
README is always the same logo. Each size has its own row, because a shape that is only scaled lands
between pixels at most icon sizes and looks soft. Run it again after changing a number:

    python scripts/draw_logo.py
"""

from __future__ import annotations

import io
import re
import struct
from pathlib import Path
from typing import NamedTuple

from PIL import Image, ImageDraw

BRAND = Path(__file__).resolve().parent.parent / "assets" / "brand"

TILE, FRAME, CURSOR = "#0f3d38", "#f5eef7", "#5fdcc8"
INK_ON_LIGHT = "#170d1c"


class Mark(NamedTuple):
    """Where the logo's edges fall at one size, in whole pixels from the top left."""

    left: int  # the frame's left edge
    seam: int  # where the frame ends and the cursor begins
    right: int  # the cursor's right edge
    top: int  # the cursor's top
    frame_top: int
    bottom: int  # of the frame and of the cursor
    stroke: int  # how thick the frame is


# The sizes Microsoft lists for a Windows app icon, at every display scale.
MARKS = {
    16: Mark(3, 11, 13, 2, 6, 14, 2),
    20: Mark(4, 13, 16, 2, 8, 18, 3),
    24: Mark(4, 17, 20, 3, 9, 21, 3),
    30: Mark(5, 21, 25, 4, 10, 26, 4),
    32: Mark(6, 22, 26, 4, 12, 28, 4),
    36: Mark(6, 25, 30, 4, 13, 32, 5),
    40: Mark(7, 28, 33, 5, 15, 35, 5),
    48: Mark(9, 33, 39, 6, 18, 42, 6),
    60: Mark(11, 41, 49, 7, 22, 53, 8),
    64: Mark(12, 44, 52, 8, 24, 56, 8),
    72: Mark(13, 50, 59, 9, 27, 63, 9),
    80: Mark(15, 55, 65, 10, 30, 70, 10),
    96: Mark(18, 66, 78, 12, 36, 84, 12),
    256: Mark(48, 176, 208, 32, 96, 224, 32),
}
PICTURES = (256, 512, 1024)  # the sizes that also get a PNG of their own
SHARP_BELOW = 32  # at these sizes a rounded corner only blurs the frame and the cursor
SMOOTH = 8  # how many times larger a picture is drawn before it is shrunk


def mark_for(size: int) -> Mark:
    """The edges at a size. Past the table, only whole multiples of 64 are drawn."""
    if size in MARKS:
        return MARKS[size]
    if size % 64:
        raise ValueError(f"No drawing for {size} pixels. Add a row to MARKS.")
    return Mark(*(edge * (size // 64) for edge in MARKS[64]))


def draw_icon(size: int) -> Image.Image:
    """The logo on its tile, size by size pixels, see-through outside the tile."""
    m, s = mark_for(size), SMOOTH
    sharp = size < SHARP_BELOW
    frame_corner = 0 if sharp else round(size * 3 / 64 * s)
    cursor_corner = 0 if sharp else round(size * 2 / 64 * s)
    picture = Image.new("RGB", (size * s, size * s), TILE)
    pen = ImageDraw.Draw(picture)

    def box(left: int, top: int, right: int, bottom: int) -> tuple[int, int, int, int]:
        # Pillow counts the last pixel as part of the shape.
        return left * s, top * s, right * s - 1, bottom * s - 1

    pen.rounded_rectangle(
        box(m.left, m.frame_top, m.seam, m.bottom),
        frame_corner,
        FRAME,
        corners=(True, False, False, True),
    )
    k = m.stroke
    pen.rectangle(box(m.left + k, m.frame_top + k, m.seam, m.bottom - k), TILE)
    # The corner that touches the frame stays square, or a notch would show there.
    pen.rounded_rectangle(
        box(m.seam, m.top, m.right, m.bottom),
        cursor_corner,
        CURSOR,
        corners=(True, True, True, False),
    )
    shape = Image.new("L", picture.size, 0)
    ImageDraw.Draw(shape).rounded_rectangle(box(0, 0, size, size), round(size * 14 / 64 * s), 255)
    icon = picture.resize((size, size), Image.Resampling.BOX)
    icon.putalpha(shape.resize((size, size), Image.Resampling.BOX))
    return icon


def png(icon: Image.Image) -> bytes:
    data = io.BytesIO()
    icon.save(data, "PNG", optimize=True)
    return data.getvalue()


def bitmap(icon: Image.Image) -> bytes:
    """An uncompressed icon picture: blue, green, red and alpha, with the bottom row first."""
    width, height = icon.size
    # The height counts twice: the picture, then a mask that Windows wants even with alpha.
    header = struct.pack("<IiiHHIIiiII", 40, width, height * 2, 1, 32, 0, 0, 0, 0, 0, 0)
    flipped = icon.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    red, green, blue, alpha = flipped.split()
    pixels = Image.merge("RGBA", (blue, green, red, alpha)).tobytes()
    row_length = (width + 31) // 32 * 4
    mask = bytearray()
    see_through = alpha.tobytes()
    for row in range(height):
        bits = bytearray(row_length)
        for column in range(width):
            if see_through[row * width + column] == 0:
                bits[column // 8] |= 0x80 >> (column % 8)
        mask += bits
    return header + pixels + bytes(mask)


def icon_file(sizes: tuple[int, ...] = tuple(MARKS)) -> bytes:
    """A Windows .ico with every size drawn by itself. Pillow's writer would shrink one picture."""
    pictures = [png(draw_icon(n)) if n >= 256 else bitmap(draw_icon(n)) for n in sizes]
    start = 6 + 16 * len(sizes)
    listing, body = struct.pack("<HHH", 0, 1, len(sizes)), b""
    for size, data in zip(sizes, pictures, strict=True):
        side = size % 256  # 0 stands for 256
        listing += struct.pack("<BBBBHHII", side, side, 0, 0, 1, 32, len(data), start + len(body))
        body += data
    return listing + body


# The drawing on a 64 grid. The frame runs 1 under the cursor, so no line of tile shows at the seam.
FRAME_64 = "M15 24h30v8H20v16h25v8H15a3 3 0 0 1-3-3V27a3 3 0 0 1 3-3z"
CURSOR_64 = "M46 8h4a2 2 0 0 1 2 2v44a2 2 0 0 1-2 2h-6V10a2 2 0 0 1 2-2z"
# The same on a 16 grid with square corners, for anything under 32 pixels.
FRAME_16 = "M3 6h9v2H5v4h7v2H3z"
CURSOR_16 = "M11 2h2v12h-2z"


def svg(label: str, view: str, body: str) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{view}" role="img" aria-label="{label}">'
        f"{body}</svg>\n"
    )


def mark_svg() -> str:
    return (
        f'<rect width="64" height="64" rx="14" fill="{TILE}"/>'
        f'<path fill="{FRAME}" d="{FRAME_64}"/><path fill="{CURSOR}" d="{CURSOR_64}"/>'
    )


def one_colour_svg(ink: str) -> str:
    """The d alone, in one ink, cropped to its own edges with a quarter of its stroke around it."""
    return svg("Dubframe", "10 6 44 52", f'<path fill="{ink}" d="{FRAME_64}{CURSOR_64}"/>')


def with_name_svg(ink: str) -> str:
    """The mark with the name beside it. The name is an outline, so no font is needed to see it."""
    drawing = (BRAND / "dubframe-name.svg").read_text(encoding="utf-8")
    outline = re.search(r' d="([^"]+)"', drawing)[1]
    width = int(re.search(r'viewBox="\S+ \S+ (\d+)', drawing)[1])
    # The name is drawn 1000 units high. Its capital D is 660 of them and sits level with the mark.
    scale = 46 / 1000
    total = round(64 + 20 + width * scale)
    name = f'<path fill="{ink}" transform="translate(82 47.2) scale({scale})" d="{outline}"/>'
    return svg("Dubframe", f"0 0 {total} 64", mark_svg() + name)


def files() -> dict[str, bytes]:
    """Every file this script makes, by name."""
    small = (
        f'<rect width="16" height="16" rx="3.5" fill="{TILE}"/>'
        f'<path fill="{FRAME}" d="{FRAME_16}"/><path fill="{CURSOR}" d="{CURSOR_16}"/>'
    )
    drawings = {
        "dubframe-mark.svg": svg("Dubframe", "0 0 64 64", mark_svg()),
        "dubframe-mark-small.svg": svg("Dubframe", "0 0 16 16", small),
        "dubframe-mark-black.svg": one_colour_svg("#000000"),
        "dubframe-mark-white.svg": one_colour_svg("#ffffff"),
        "dubframe-logo-on-dark.svg": with_name_svg(FRAME),
        "dubframe-logo-on-light.svg": with_name_svg(INK_ON_LIGHT),
    }
    made = {name: text.encode() for name, text in drawings.items()}
    made |= {f"dubframe-{size}.png": png(draw_icon(size)) for size in PICTURES}
    made["dubframe.ico"] = icon_file()
    return made


def main() -> None:
    for name, data in files().items():
        (BRAND / name).write_bytes(data)
        print(f"{name}: {len(data):,} bytes")


if __name__ == "__main__":
    main()
