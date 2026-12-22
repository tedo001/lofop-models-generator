"""The workspaces against a real (tiny) dataset and checkpoint, on the CPU."""

from pathlib import Path

import numpy as np
import pytest

from conftest import FAKE_CUDA, make_state

pytest.importorskip("torch")


def wait_job(qtbot, page):
    qtbot.waitUntil(lambda: page.job is not None and not page.job.running, timeout=300_000)


def test_custom_spec():
    from lmg.ui.pages.common import custom_spec

    assert custom_spec("coco", "t.json", "v.json", "imgs") == {
        "format": "coco", "train_source": "t.json", "val_source": "v.json",
        "train_image_root": "imgs", "val_image_root": "imgs"}
    assert custom_spec("yolo", "root") == {"format": "yolo", "train_source": "root"}


def test_datasets_page_checks_and_selects(qtbot, shapes_coco):
    from lmg.ui.pages.datasets import DatasetsPage

    state = make_state(FAKE_CUDA)
    page = DatasetsPage(state)
    qtbot.addWidget(page)
    page.load("shapes", shapes_coco)
    wait_job(qtbot, page)
    assert page.stats.values[0].text() == "16"
    assert page.use_button.isEnabled()
    with qtbot.waitSignal(page.navigate):
        page.use_for_training()
    assert state.dataset.label == "shapes" and state.dataset.num_images == 16
    assert state.dataset.class_names and state.dataset.has_val

    page.render_preview()
    wait_job(qtbot, page)
    assert (state.home / "previews" / "batch_preview.png").is_file()


def test_datasets_page_reports_a_broken_dataset(qtbot, tmp_path):
    from lmg.ui.pages.datasets import DatasetsPage

    page = DatasetsPage(make_state())
    qtbot.addWidget(page)
    page.load("missing", {"format": "coco", "train_source": str(tmp_path / "none.json")})
    wait_job(qtbot, page)
    assert "failed" in page.log.toPlainText()
    assert not page.use_button.isEnabled()


def test_dashboard_draws_telemetry(qtbot):
    from lmg.ui.pages.dashboard import DashboardPage

    state = make_state(FAKE_CUDA)
    page = DashboardPage(state)
    qtbot.addWidget(page)
    state.begin_run(state.runs_root / "r", 10, resume=False)
    for index in range(4):
        state.telemetry.on_batch({"epoch": 0, "batch": index, "batches": 4,
                                  "losses": {"total": 2.0 - index * 0.1, "box": 1.0},
                                  "lr": 0.01, "images": 16, "seconds": 0.25,
                                  "memory_mb": 2048.0})
    state.telemetry.on_epoch({"epoch": 0, "loss": 1.8,
                              "metrics": {"map50_95": 0.25, "map50": 0.4}})
    page.redraw()
    assert page.stats.values[0].text() == "1/10"
    assert page.stats.values[1].text() == "0.2500"
    assert page.stats.values[3].text() == "2.0 GB"
    assert page.loss_chart.has_data() and page.metrics_chart.has_data()


def test_benchmark_row(tiny_checkpoint):
    from lmg.ui.pages.dashboard import bench_row, benchmark

    result = benchmark(str(tiny_checkpoint), 64, progress=print)
    row = bench_row(result)
    assert row[0] == "run/best.pt" and row[1] == row[2] == "N/A"
    assert row[3].endswith(" M") and row[7].endswith(" MB")


def test_telemetry_resumes_with_the_run(qtbot, tmp_path):
    state = make_state(FAKE_CUDA)
    run = tmp_path / "run"
    state.begin_run(run, 5, resume=False)
    state.telemetry.on_epoch({"epoch": 0, "loss": 1.0, "metrics": {"map50_95": 0.1}})
    state.save_telemetry()
    state.begin_run(run, 5, resume=True)
    assert state.telemetry.epoch_x == [1]
    state.begin_run(run, 5, resume=False)
    assert state.telemetry.epoch_x == []


def test_validate_evaluate_and_predict(qtbot, tiny_checkpoint, shapes_coco, shapes_names):
    from lofop.training import DetectionMetrics

    from lmg.ui.pages.validate import ValidatePage, evaluate

    result = evaluate(str(tiny_checkpoint), shapes_coco, "cpu", None, progress=print)
    assert isinstance(result["metrics"], DetectionMetrics)
    state = make_state()
    page = ValidatePage(state)
    qtbot.addWidget(page)
    metrics = DetectionMetrics(map50=0.5, map50_95=0.3, precision=0.6, recall=0.4,
                               per_class_ap50={0: 0.5, 1: 0.2}, f1=0.48,
                               confusion_classes=[0, 1],
                               confusion_matrix=[[3, 1, 0], [0, 2, 1], [1, 0, 0]])
    page.show_metrics(metrics, shapes_names, [("mAP@50", 0.5, 0.7)])
    assert page.metrics.values[0].text() == "0.3000"
    assert page.confusion.rowCount() == 3
    assert not page.compare_table.isHidden()

    page.predict_picker.set_path(str(tiny_checkpoint))
    page.load_model()
    assert page.model is not None
    assert page.class_filter.count() == len(shapes_names) + 1
    images = Path(shapes_coco["train_image_root"])
    page.open("folder", images)
    assert page.source.count == 16 and page.frame is not None
    assert "detections" in page.predict_note.text()
    page.seek(5)
    assert page.source.index == 5
    page.class_filter.setCurrentIndex(1)
    page.conf.setValue(90)
    assert "detections" in page.predict_note.text()


def test_video_source(tmp_path):
    cv2 = pytest.importorskip("cv2")
    from lmg.ui.pages.validate import FrameSource

    path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
    for value in range(12):
        writer.write(np.full((48, 64, 3), value * 20, np.uint8))
    writer.release()
    source = FrameSource("video", path)
    assert source.count == 12
    first = source.read(0)
    assert first.shape == (48, 64, 3)
    source.read()
    assert source.index == 1
    assert source.read(11) is not None and source.read() is None
    source.close()


def test_export_onnx_and_release(tiny_checkpoint, tmp_path, shapes_coco):
    pytest.importorskip("onnx")
    from lmg.tasks import calibration_inputs
    from lmg.ui.pages.export import export_model, publish

    written = export_model(str(tiny_checkpoint), fmt="onnx", out=tmp_path / "m.onnx",
                           fuse=True, half=False, dynamic=False, device="cpu",
                           data=None, progress=lambda m: None)
    assert written.is_file()
    inputs = calibration_inputs(shapes_coco, 64, count=3)
    assert len(inputs) == 3 and tuple(inputs[0].shape) == (1, 3, 64, 64)

    pytest.importorskip("onnxruntime")
    result = publish(str(tiny_checkpoint), variant="lofop-n", image_size=64,
                     out_dir=tmp_path / "release", repo="someone/weights", token="",
                     upload=False, progress=lambda m: None)
    checksums = result["release"].checksums
    assert set(checksums) == {"lofop-n.pt", "lofop-n.onnx"}
    assert all(len(digest) == 64 for digest in checksums.values())
    assert result["urls"] == [] and result["manifest"].is_file()


def test_export_page_options(qtbot):
    from lmg.ui.pages.export import ExportPage

    page = ExportPage(make_state())
    qtbot.addWidget(page)
    assert page.format.findData("tensorrt") == -1  # proprietary licence: not offered
    for fmt, half, dynamic in (("onnx", False, True), ("openvino", True, True),
                               ("litert", False, False)):
        page.format.setCurrentIndex(page.format.findData(fmt))
        assert (page.half.isEnabled(), page.dynamic.isEnabled()) == (half, dynamic), fmt
    assert page.repo.text() == "tedo001/LOFOPV1-WEIGHTS"
    assert page.token.echoMode() == page.token.EchoMode.Password
    index = page.format.findData("torchscript")
    assert "deprecated" in page.format.itemText(index).lower()
    page.format.setCurrentIndex(index)
    assert "deprecated in PyTorch" in page.format_note.text()


def test_box_outlines_stay_visible_when_a_photo_is_scaled_down():
    from lmg.ui.pages.common import display_line_width

    # A 640 px photo shown 320 px wide: 2 image pixels per screen pixel, 3 on screen.
    assert display_line_width((640, 480), (320, 400)) == 6
    # A 4000 px photo in a 500 px view keeps a 3 px outline on screen.
    assert display_line_width((4000, 3000), (500, 500)) == 24
    # Small images shown at full size still get at least 2 px.
    assert display_line_width((64, 64), (400, 400)) == 3
    assert display_line_width((64, 64), (400, 400), pixels=1) == 2
