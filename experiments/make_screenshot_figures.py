"""Compose the paper figures from application screenshots (no plots).

Fig. 1: four workspaces of LOFOP Models Generator, one panel each.
Fig. 2: the Validate & Predict playground on a real COCO val2017 photograph.

Usage: python make_screenshot_figures.py SHOT_DIR [OUT_DIR]
SHOT_DIR holds datasets.png, train2.png, dashboard.png, export_log.png and predict.png,
captured from the running application at 2x scale (2960 x 1880 px).
"""

from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).resolve().parent / "figures"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def panel(path: Path, box: tuple[int, int, int, int], label: str) -> Image.Image:
    im = Image.open(path).convert("RGB").crop(box)
    pad = 56
    out = Image.new("RGB", (im.width, im.height + pad), "white")
    out.paste(im, (0, pad))
    d = ImageDraw.Draw(out)
    d.text((6, 6), label, fill="black", font=ImageFont.truetype(FONT, 38))
    d.rectangle((0, pad, out.width - 1, out.height - 1), outline=(150, 150, 150), width=3)
    return out


def grid(panels: list[Image.Image], cols: int, gap: int = 40) -> Image.Image:
    w = max(p.width for p in panels)
    h = max(p.height for p in panels)
    rows = (len(panels) + cols - 1) // cols
    out = Image.new("RGB", (cols * w + (cols - 1) * gap, rows * h + (rows - 1) * gap), "white")
    for i, p in enumerate(panels):
        out.paste(p, ((i % cols) * (w + gap), (i // cols) * (h + gap)))
    return out


def main(shots: Path, out: Path = OUT) -> None:
    out.mkdir(parents=True, exist_ok=True)
    x0, x1 = 440, 2960  # content area, without the side menu
    top = grid([
        panel(shots / "datasets.png", (x0, 110, x1, 1150), "(a) Datasets"),
        panel(shots / "train2.png", (x0, 440, x1, 1480), "(b) Train & Distill"),
    ], cols=2)
    bottom = grid([
        panel(shots / "dashboard.png", (x0, 1150, x1, 1720), "(c) Live Dashboard"),
        panel(shots / "export_log.png", (x0, 1290, x1, 1860), "(d) Export & Publish"),
    ], cols=2)
    fig1 = Image.new("RGB", (max(top.width, bottom.width), top.height + bottom.height + 40),
                     "white")
    fig1.paste(top, (0, 0))
    fig1.paste(bottom, (0, top.height + 40))
    fig1.save(out / "fig1_studio_workspaces.png", dpi=(300, 300))
    fig2 = panel(shots / "predict.png", (x0 + 30, 760, x1 - 20, 1850), "")
    fig2 = fig2.crop((0, 56, fig2.width, fig2.height))
    fig2.save(out / "fig2_studio_screenshot.png", dpi=(300, 300))
    print(fig1.size, fig2.size)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) > 2 else OUT)
