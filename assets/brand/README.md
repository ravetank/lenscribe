# Dubframe's logo

A photo frame whose fourth side is a typing cursor. Together they make a lowercase d.

| File | Use it for |
| --- | --- |
| `dubframe.ico` | The Windows app and its installer. It holds 14 sizes, 16 to 256 pixels, each drawn by itself |
| `dubframe-mark.svg` | The mark at 32 pixels and up |
| `dubframe-mark-small.svg` | The mark under 32 pixels, with square corners so it stays sharp |
| `dubframe-logo-on-dark.svg`, `dubframe-logo-on-light.svg` | The mark with the name |
| `dubframe-name.svg` | The name alone |
| `dubframe-mark-white.svg`, `dubframe-mark-black.svg` | One ink, without the tile: stamps, prints, watermarks |
| `dubframe-256.png`, `dubframe-512.png`, `dubframe-1024.png` | Places that don't take an SVG |

Colours: tile `#0f3d38`, frame `#f5eef7`, cursor `#5fdcc8`. The name on a light page is `#170d1c`.

- Leave at least a quarter of the mark's width clear around it.
- Keep the frame and the cursor touching. With a gap it reads as "ol".
- Don't stretch it, tilt it or give it other colours. Where colour isn't possible, use one ink.

`python scripts/draw_logo.py` makes every file here except this one and `dubframe-name.svg`. The name
is Bricolage Grotesque ExtraBold turned into outlines. That font is under the SIL Open Font License.
