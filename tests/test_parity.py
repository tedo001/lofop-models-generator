"""The export parity gate: numeric gate, task-level INT8 gate, two-way matching."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from lmg import parity

pytest.importorskip("onnxruntime")

#: A low threshold so the untrained test model produces detections to match.
LOW = dict(score_threshold=0.05, images=4)


def _onnx(checkpoint, out):
    from lmg.tasks import export_model

    return export_model(str(checkpoint), fmt="onnx", out=out, fuse=True, half=False,
                        dynamic=False, device="cpu", data=None,
                        progress=lambda m: None, parity=False)


def test_onnx_export_passes_the_numeric_gate(tiny_checkpoint, shapes_coco, tmp_path):
    written = _onnx(tiny_checkpoint, tmp_path / "m.onnx")
    report = parity.check(tiny_checkpoint, written, fmt="onnx", data=shapes_coco,
                          config=parity.ParityConfig(**LOW))
    assert report.gate == "numeric" and report.precision == "fp32"
    assert report.passed, report.summary()
    assert report.max_diff is not None and report.max_diff <= report.tolerance == 1e-3
    assert report.images == 4 and "val split" in report.image_source
    assert report.reference_detections > 0
    assert report.missing == report.extra == 0
    assert report.map_drop is not None  # shapes images carry labels
    assert "4 images" in report.summary()


def test_a_different_model_fails_the_numeric_gate(tiny_checkpoint, shapes_names, tmp_path):
    from lofop import LOFOP

    other = tmp_path / "other" / "best.pt"
    other.parent.mkdir()
    import torch

    torch.manual_seed(123)
    LOFOP("lofop-n", device="cpu", image_size=64, class_names=shapes_names).save(other)
    wrong = _onnx(other, tmp_path / "other.onnx")
    report = parity.check(tiny_checkpoint, wrong, fmt="onnx", data=None,
                          config=parity.ParityConfig(**LOW))
    assert report.passed is False
    assert report.max_diff > 1e-3
    assert any("raw outputs differ" in reason for reason in report.reasons)
    assert report.image_source.startswith("random images")


def _results(boxes, scores, labels):
    return SimpleNamespace(boxes=np.array(boxes, dtype=float).reshape(-1, 4),
                           scores=np.array(scores, dtype=float),
                           labels=np.array(labels, dtype=int))


def test_matching_is_two_way_and_flags_extra_and_missing():
    reference = _results([[0, 0, 10, 10], [20, 20, 30, 30]], [0.9, 0.8], [0, 1])
    backend = _results([[0, 0, 10, 10.2], [50, 50, 60, 60], [20, 20, 30, 30]],
                       [0.9, 0.7, 0.8], [0, 0, 2])
    matched, missing, extra = parity.match_detections(reference, backend, iou=0.9)
    assert matched == 1          # the class-0 box
    assert missing == [1]        # class 1 at (20, 20): the backend says class 2
    assert extra == [1, 2]       # the box at (50, 50), and the class-2 box


def test_int8_uses_the_task_level_gate(tiny_checkpoint, shapes_coco, tmp_path):
    quant = pytest.importorskip("onnxruntime.quantization")
    fp32 = _onnx(tiny_checkpoint, tmp_path / "m.onnx")
    int8 = tmp_path / "m-int8.onnx"
    # Unsigned weights: older ONNX Runtime CPU builds (1.23) have no ConvInteger kernel
    # for signed ones, and the gate, not the quantization scheme, is under test.
    quant.quantize_dynamic(str(fp32), str(int8), weight_type=quant.QuantType.QUInt8)
    lenient = parity.check(tiny_checkpoint, int8, fmt="onnx", precision="int8",
                           data=shapes_coco,
                           config=parity.ParityConfig(min_match_rate=0.0, max_map_drop=1.0,
                                                      **LOW))
    assert lenient.gate == "task" and lenient.max_diff is None
    assert lenient.match_rate is not None and lenient.map_drop is not None
    assert lenient.passed, lenient.summary()
    strict = parity.check(tiny_checkpoint, int8, fmt="onnx", precision="int8",
                          data=shapes_coco,
                          config=parity.ParityConfig(min_match_rate=1.01, **LOW))
    assert strict.passed is False
    assert any("match rate" in reason for reason in strict.reasons)


def test_int8_gate_is_inconclusive_without_reference_detections(tiny_checkpoint, shapes_coco,
                                                                tmp_path):
    """No PyTorch detections means nothing to match: not a pass, not a fail."""
    quant = pytest.importorskip("onnxruntime.quantization")
    fp32 = _onnx(tiny_checkpoint, tmp_path / "m.onnx")
    int8 = tmp_path / "m-int8.onnx"
    quant.quantize_dynamic(str(fp32), str(int8), weight_type=quant.QuantType.QUInt8)
    report = parity.check(tiny_checkpoint, int8, fmt="onnx", precision="int8",
                          data=shapes_coco,
                          config=parity.ParityConfig(images=4, score_threshold=0.999))
    assert report.reference_detections == 0
    assert report.passed is None
    assert any(reason.startswith("inconclusive") for reason in report.reasons)
    assert report.summary().startswith("parity INCONCLUSIVE")


def test_a_format_without_a_runtime_is_skipped_not_passed(tiny_checkpoint, tmp_path):
    report = parity.check(tiny_checkpoint, tmp_path / "m.npu", fmt="my-npu")
    assert report.gate == "skipped" and report.passed is None
    assert "skipped" in report.summary()


def test_precision_of_each_export():
    assert parity.precision_of("onnx") == "fp32"
    assert parity.precision_of("openvino", half=True) == "fp16"
    assert parity.precision_of("onnx", half=True) == "fp32"  # ONNX export ignores half


def test_export_runs_the_gate_and_saves_its_report(tiny_checkpoint, shapes_coco, tmp_path):
    from lmg.tasks import export_model

    seen = []
    written = export_model(str(tiny_checkpoint), fmt="onnx", out=tmp_path / "m.onnx",
                           fuse=True, half=False, dynamic=False, device="cpu",
                           data=shapes_coco, progress=seen.append, parity_images=3)
    report = json.loads((tmp_path / "m.onnx.parity.json").read_text())
    assert written.is_file() and report["passed"] is True and report["images"] == 3
    assert any(isinstance(m, str) and m.startswith("parity passed") for m in seen)
