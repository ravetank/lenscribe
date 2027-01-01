"""The logo files: every size is there, matches its drawing, and loads on Windows."""

import importlib.util
import io
import struct
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
BRAND = ROOT / "assets" / "brand"
WINDOWS_SIZES = [16, 20, 24, 30, 32, 36, 40, 48, 60, 64, 72, 80, 96, 256]


@pytest.fixture(scope="module")
def logo():
    spec = importlib.util.spec_from_file_location("draw_logo", ROOT / "scripts" / "draw_logo.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["draw_logo"] = module
    spec.loader.exec_module(module)
    yield module
    del sys.modules["draw_logo"]


def entries(data: bytes) -> dict[int, bytes]:
    """Each picture in an .ico, by its size."""
    reserved, kind, count = struct.unpack_from("<HHH", data)
    assert (reserved, kind) == (0, 1)
    found = {}
    for i in range(count):
        wide, high, *_, bits, length, offset = struct.unpack_from("<BBBBHHII", data, 6 + 16 * i)
        assert wide == high and bits == 32
        assert offset + length <= len(data)
        found[wide or 256] = data[offset : offset + length]
    return found


def test_the_icon_holds_every_size_windows_asks_for():
    assert sorted(entries((BRAND / "dubframe.ico").read_bytes())) == WINDOWS_SIZES


@pytest.mark.parametrize("size", WINDOWS_SIZES)
def test_each_picture_in_the_icon_is_its_own_drawing(logo, size):
    with Image.open(BRAND / "dubframe.ico") as icon:
        shown = icon.ico.getimage((size, size)).convert("RGBA")
    assert shown.size == (size, size)
    # Compared as pixels: the same picture can be packed differently by another version of zlib.
    assert shown.tobytes() == logo.draw_icon(size).tobytes()


@pytest.mark.parametrize("size", WINDOWS_SIZES)
def test_the_cursor_closes_the_frame_at_every_size(logo, size):
    """A gap between them reads as "ol", and a blurred edge looks soft in the taskbar."""
    m, icon = logo.mark_for(size), logo.draw_icon(size).convert("RGB")
    frame, cursor, tile = (
        tuple(bytes.fromhex(c[1:])) for c in (logo.FRAME, logo.CURSOR, logo.TILE)
    )
    arm = m.frame_top + m.stroke // 2
    assert icon.getpixel((m.seam - 1, arm)) == frame
    assert icon.getpixel((m.seam, arm)) == cursor
    assert icon.getpixel((m.right - 1, arm)) == cursor
    assert icon.getpixel((m.right, arm)) == tile
    middle = (m.frame_top + m.bottom) // 2
    assert icon.getpixel((m.left - 1, middle)) == tile
    assert icon.getpixel((m.left, middle)) == frame
    assert icon.getpixel((m.left + m.stroke, middle)) == tile
    # The d is upright and centred on its tile, to within a pixel.
    assert abs(m.left - (size - m.right)) <= 1
    assert abs(m.top - (size - m.bottom)) <= 1


def test_the_saved_files_match_the_script(logo):
    for name, data in logo.files().items():
        saved = (BRAND / name).read_bytes()
        if name.endswith(".svg"):
            assert saved.decode().split() == data.decode().split(), name
        else:
            with Image.open(io.BytesIO(saved)) as a, Image.open(io.BytesIO(data)) as b:
                assert a.convert("RGBA").tobytes() == b.convert("RGBA").tobytes(), name


def test_the_drawings_need_no_font_and_no_network():
    drawings = sorted(BRAND.glob("*.svg"))
    assert len(drawings) == 7
    for path in drawings:
        text = path.read_text(encoding="utf-8")
        tags = {element.tag.rsplit("}", 1)[-1] for element in ET.fromstring(text).iter()}
        assert tags <= {"svg", "path", "rect"} | {ET.Comment}, path.name
        assert "href" not in text and "url(" not in text, path.name


def test_a_size_without_a_drawing_is_refused(logo):
    with pytest.raises(ValueError, match="No drawing for 50 pixels"):
        logo.draw_icon(50)


@pytest.mark.skipif(sys.platform != "win32", reason="asks Windows itself to load the icon")
@pytest.mark.parametrize("size", WINDOWS_SIZES)
def test_windows_loads_each_size_as_drawn(logo, size):
    """Windows picks the picture, and its pixels are the drawing's, so nothing was scaled."""
    import ctypes
    from ctypes import wintypes

    class IconInfo(ctypes.Structure):
        _fields_ = [
            ("is_icon", wintypes.BOOL),
            ("hot_x", wintypes.DWORD),
            ("hot_y", wintypes.DWORD),
            ("mask", wintypes.HBITMAP),
            ("colour", wintypes.HBITMAP),
        ]

    user = ctypes.WinDLL("user32", use_last_error=True)
    gdi = ctypes.WinDLL("gdi32", use_last_error=True)
    user.LoadImageW.restype = wintypes.HANDLE
    user.LoadImageW.argtypes = [
        wintypes.HINSTANCE,
        wintypes.LPCWSTR,
        wintypes.UINT,
        ctypes.c_int,
        ctypes.c_int,
        wintypes.UINT,
    ]
    user.GetIconInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(IconInfo)]
    user.DestroyIcon.argtypes = [wintypes.HANDLE]
    user.GetDC.restype = wintypes.HDC
    user.GetDC.argtypes = [wintypes.HWND]
    user.ReleaseDC.argtypes = [wintypes.HWND, wintypes.HDC]
    gdi.DeleteObject.argtypes = [wintypes.HGDIOBJ]
    gdi.GetDIBits.argtypes = [
        wintypes.HDC,
        wintypes.HBITMAP,
        wintypes.UINT,
        wintypes.UINT,
        ctypes.c_void_p,
        ctypes.c_void_p,
        wintypes.UINT,
    ]

    load_icon, from_file = 1, 0x10
    handle = user.LoadImageW(None, str(BRAND / "dubframe.ico"), load_icon, size, size, from_file)
    assert handle, ctypes.WinError(ctypes.get_last_error())
    info = IconInfo()
    screen = user.GetDC(None)
    try:
        assert user.GetIconInfo(handle, ctypes.byref(info))
        # A negative height asks for the top row first.
        header = ctypes.create_string_buffer(
            struct.pack("<IiiHHIIiiII", 40, size, -size, 1, 32, 0, 0, 0, 0, 0, 0), 64
        )
        pixels = ctypes.create_string_buffer(size * size * 4)
        assert gdi.GetDIBits(screen, info.colour, 0, size, pixels, header, 0) == size
    finally:
        user.ReleaseDC(None, screen)
        gdi.DeleteObject(info.mask)
        gdi.DeleteObject(info.colour)
        user.DestroyIcon(handle)
    blue, green, red, alpha = Image.frombytes("RGBA", (size, size), pixels.raw).split()
    assert alpha.tobytes() == logo.draw_icon(size).getchannel("A").tobytes()
    solid = Image.merge("RGB", (red, green, blue))
    # Only the see-through corners may carry another colour, and nobody sees those.
    expected = logo.draw_icon(size).convert("RGB")
    for at, seen in enumerate(alpha.tobytes()):
        if seen == 255:
            where = (at % size, at // size)
            assert solid.getpixel(where) == expected.getpixel(where)
