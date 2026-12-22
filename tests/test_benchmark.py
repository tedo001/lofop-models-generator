"""Issue #3: aligned Benchmark table with mAP@50 and mAP@50-95."""

import pytest
from PySide6.QtCore import Qt

from conftest import FAKE_CUDA, make_state
from lmg.state import DatasetChoice

pytest.importorskip("torch")

LEFT = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter


def test_bench_row_formats_accuracy():
    from lmg.ui.pages.dashboard import BENCH_COLUMNS, bench_row

    result = {"name": "/r/n-15-12-2026/last.pt", "parameters": 1.81e6, "flops": 8.89e9,
              "gpu_fps": 85.4, "cpu_fps": 18.4, "size_mb": 7.3, "int8_mb": 1.81,
              "map50": 0.61234, "map50_95": 0.41}
    row = bench_row(result)
    assert len(row) == len(BENCH_COLUMNS)
    assert dict(zip(BENCH_COLUMNS, row, strict=True)) == {
        "Model": "n-15-12-2026/last.pt", "mAP@50": "0.6123", "mAP@50-95": "0.4100",
        "Params": "1.81 M", "GFLOPs": "8.89", "CUDA FPS": "85.4", "CPU FPS": "18.4",
        "FP32 size": "7.3 MB", "INT8 size (est.)": "1.8 MB (est.)"}
    result.update(map50=None, map50_95=None)
    assert bench_row(result)[1:3] == ["N/A", "N/A"]


def test_benchmark_measures_map_on_the_val_split(tiny_checkpoint, shapes_coco, shapes_names):
    from lmg.tasks import benchmark

    result = benchmark(str(tiny_checkpoint), 64, progress=print, data=shapes_coco,
                       class_names=list(shapes_names))
    assert isinstance(result["map50"], float) and 0.0 <= result["map50"] <= 1.0
    assert isinstance(result["map50_95"], float) and result["map50_95"] <= result["map50"]
    assert result["accuracy_note"] == ""


def test_benchmark_records_its_timing_protocol(tiny_checkpoint):
    import torch

    from lmg.tasks import benchmark
    from lmg.ui.pages.dashboard import protocol_text

    result = benchmark(str(tiny_checkpoint), 64, progress=print)
    protocol = result["protocol"]
    assert protocol["batch"] == 1 and protocol["image_size"] == 64
    assert protocol["warmup"] == 3 and protocol["iterations"] == 10
    assert protocol["cpu_threads"] == torch.get_num_threads()
    assert "no image decoding" in protocol["timed"]
    assert result["int8_mb_estimated"] is True
    text = protocol_text(result)
    assert "batch 1" in text and "64 px" in text and "median of 10 runs" in text


def test_benchmark_times_a_checkpoint_at_its_own_input_size(tiny_checkpoint):
    """A model trained at 64 px is timed at 64 px, not at a fixed 640."""
    from lofop import LOFOP

    from lmg.tasks import benchmark

    assert LOFOP(str(tiny_checkpoint), device="cpu").image_size == 64
    result = benchmark(str(tiny_checkpoint), progress=print)
    assert result["protocol"]["image_size"] == 64
    assert benchmark(str(tiny_checkpoint), 96, progress=print)["protocol"]["image_size"] == 96


def test_recorded_protocol_matches_lofops_timer():
    """If LOFOP changes how it times a model, the recorded protocol must change too."""
    import inspect

    from lofop.utils.benchmark import measure_fps

    from lmg.tasks import TIMING_PROTOCOL

    signature = inspect.signature(measure_fps)
    assert signature.parameters["repeats"].default == TIMING_PROTOCOL["iterations"]
    source = inspect.getsource(measure_fps)
    assert f"for _ in range({TIMING_PROTOCOL['warmup']}):" in source
    assert "statistics.median" in source and "torch.randn(1, 3" in source


def test_benchmark_skips_map_for_other_classes(tiny_checkpoint, shapes_coco):
    from lmg.tasks import benchmark

    result = benchmark(str(tiny_checkpoint), 64, progress=print, data=shapes_coco,
                       class_names=["cat", "dog"])
    assert result["map50"] is None and "classes" in result["accuracy_note"]


def test_table_headers_align_with_their_cells(qtbot):
    from lmg.ui.pages.dashboard import BENCH_COLUMNS, DashboardPage

    page = DashboardPage(make_state(FAKE_CUDA))
    qtbot.addWidget(page)
    header = page.table.horizontalHeader()
    assert [page.table.horizontalHeaderItem(i).text() for i in range(len(BENCH_COLUMNS))] \
        == list(BENCH_COLUMNS)
    assert header.defaultAlignment() == LEFT
    page._bench_done({"name": "/r/run/best.pt", "parameters": 1e6, "flops": 1e9,
                      "gpu_fps": None, "cpu_fps": 10.0, "size_mb": 4.0, "int8_mb": 1.0,
                      "map50": None, "map50_95": None,
                      "accuracy_note": "no validation dataset loaded"})
    for column in range(page.table.columnCount()):
        cell = page.table.item(0, column)
        assert Qt.AlignmentFlag(cell.textAlignment()) == LEFT
        assert not cell.flags() & Qt.ItemFlag.ItemIsEditable
    assert "N/A" in page.bench_note.text() and "Datasets" in page.bench_note.text()


def test_measure_fills_map_from_the_selected_dataset(qtbot, tiny_checkpoint, shapes_coco,
                                                       shapes_names):
    from lmg.ui.pages.dashboard import DashboardPage

    state = make_state(FAKE_CUDA)
    state.inference_device = lambda: "cpu"
    state.set_dataset(DatasetChoice("shapes", shapes_coco, list(shapes_names), 16))
    page = DashboardPage(state)
    qtbot.addWidget(page)
    page.picker.set_path(str(tiny_checkpoint))
    page.run_benchmark()
    qtbot.waitUntil(lambda: page.job is not None and not page.job.running, timeout=300_000)
    qtbot.waitUntil(lambda: page.table.rowCount() == 1, timeout=10_000)
    assert page.table.item(0, 1).text() != "N/A"
    float(page.table.item(0, 1).text())
    assert "shapes val split" in page.bench_note.text()
    assert "64 px" in page.bench_note.text()  # the checkpoint's size, not 640


@pytest.mark.parametrize("attributes", [("hf_model",), ("rf_model", "model", "model"), ("model",)])
def test_benchmark_finds_the_network_of_every_model_kind(attributes):
    """Adapters keep their network in ``hf_model`` or inside ``rf_model``, not in ``model``."""
    from types import SimpleNamespace

    from lmg.tasks import _network

    network = model = object()
    for name in reversed(attributes):
        model = SimpleNamespace(**{name: model})
    assert _network(model) is network
