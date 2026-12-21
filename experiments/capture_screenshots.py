"""Capture the application screenshots that the paper figures are composed from.

Runs the real main window offscreen at 2x scale on a machine without CUDA and
saves full-window PNGs (2960 x 1880 px)::

    QT_QPA_PLATFORM=offscreen QT_SCALE_FACTOR=2 \\
        python capture_screenshots.py SHOT_DIR [datasets train dashboard export predict]

Needs ``work/coco/val500`` (``prepare_coco_val500.py``) and, for the dashboard
and export steps,
the E2 seed-0 student named in ``results/e2/student_seed0.json`` (``e2_studio_workflow.py``).
Then ``python make_screenshot_figures.py SHOT_DIR`` builds Fig. 1 and Fig. 2.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "tests"))
from common import RESULTS, WORK  # noqa: E402

STEPS = ("datasets", "train", "dashboard", "export", "predict")
PHOTO = "000000017029.jpg"  # COCO val2017, Flickr, CC BY 2.0


def main(out: Path, steps: list[str]) -> None:
    # A fresh, neutral studio home so no earlier runs or local paths appear.
    home = Path(os.environ.get("STUDIO_HOME", WORK / "studio-home"))
    shutil.rmtree(home, ignore_errors=True)
    os.environ["LMG_HOME"] = str(home)
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    out.mkdir(parents=True, exist_ok=True)

    from PySide6.QtCore import QEventLoop, QTimer
    from PySide6.QtWidgets import QApplication, QScrollArea

    app = QApplication([])
    from conftest import NO_CUDA, make_state

    from lmg.ui import theme
    from lmg.ui.window import MainWindow

    theme.apply(app, "light")
    coco = WORK / "coco"
    data = {"format": "coco", "train_source": str(coco / "val500.json"),
            "val_source": str(coco / "val500.json"), "image_root": str(coco / "val500")}
    ckpt = json.loads((RESULTS / "e2" / "student_seed0.json").read_text())["best"]

    window = MainWindow(make_state(NO_CUDA))
    window.resize(1480, 940)
    window.show()

    def pump(seconds: float = 0.6) -> None:
        # Wait in an idle event loop: a busy processEvents() loop keeps one core at
        # 100 % and slows the Dashboard's timing in the worker process ~50x.
        loop = QEventLoop()
        QTimer.singleShot(int(seconds * 1000), loop.quit)
        loop.exec()

    def wait(cond, limit: float = 240) -> None:
        end = time.monotonic() + limit
        while not cond() and time.monotonic() < end:
            pump(0.2)

    def scroll(page, widget, pad: int = 20) -> None:
        area = page.findChild(QScrollArea)
        y = widget.mapTo(area.widget(), widget.rect().topLeft()).y()
        area.verticalScrollBar().setValue(max(0, y - pad))
        pump()

    def save(name: str) -> None:
        window.grab().save(str(out / name))
        print("saved", out / name)

    datasets = window.pages["Datasets"]
    window.show_page("Datasets")
    pump()
    datasets.load("COCO val2017 (500 images)", data)
    wait(lambda: datasets.checked is not None)
    if "datasets" in steps:
        scroll(datasets, datasets.health)
        save("datasets.png")
    datasets.use_for_training()
    pump()

    if "train" in steps:
        train = window.pages["Train & Distill"]
        window.show_page("Train & Distill")
        pump()
        train.use_teacher.setChecked(True)
        pump()
        scroll(train, train.use_teacher, 60)
        save("train2.png")

    # The Dashboard and Export panels show the E2 seed-0 student on the shapes-hard
    # test split: the checkpoint, input size (its own, 160 px) and images of the
    # paper's benchmark table (e6_dashboard_benchmark.py).
    shapes = WORK / "shapes"
    test = {"format": "coco", "train_source": str(shapes / "test.json"),
            "val_source": str(shapes / "test.json"), "image_root": str(shapes / "images")}
    if {"dashboard", "export"} & set(steps):
        datasets.checked = None
        datasets.load("shapes-hard test (200 images)", test)
        wait(lambda: datasets.checked is not None)
        datasets.use_for_training()
        pump()

    if "dashboard" in steps:
        board = window.pages["Live Dashboard"]
        window.show_page("Live Dashboard")
        pump()
        board.picker.set_path(ckpt)
        pump()
        board.run_benchmark()
        wait(lambda: board.table.rowCount() > 0 and board.bench_button.isEnabled())
        scroll(board, board.table, 160)
        save("dashboard.png")

    if "export" in steps:
        export = window.pages["Export & Publish"]
        window.show_page("Export & Publish")
        pump()
        export.picker.set_path(ckpt)
        pump()
        export.run_export()
        wait(lambda: not export._busy())
        pump(1)
        scroll(export, export.log, 380)
        save("export_log.png")

    if "predict" in steps:
        view = window.pages["Validate & Predict"]
        window.show_page("Validate & Predict")
        pump()
        view.predict_picker.set_path(os.environ.get("PRED_MODEL", "dfine-s"))
        pump()
        view.load_model()
        pump(1)
        view.open("photo", str(coco / "val500" / PHOTO))
        pump(2)
        scroll(view, view.original, 120)
        save("predict.png")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(Path(sys.argv[1]), sys.argv[2:] or list(STEPS))
