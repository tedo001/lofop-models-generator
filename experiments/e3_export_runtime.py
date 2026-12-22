"""E3: export footprint, export time, INT8 sensitivity and CPU latency of the
E2 models, through the studio's Export & Publish code (``lmg.tasks.export_model``).

INT8 here is ONNX Runtime static (QDQ) quantisation calibrated with the
studio's own ``calibration_inputs``; the studio itself exports FP32 and FP16
only. Accuracy of every artefact is measured the
same way: ``predict`` on the 200 test images and pycocotools.

Every artefact also goes through the studio's parity gate (``lmg.parity``) on
16 images of the val split (``pool``), timed separately from the export: the
numeric gate for FP32 and FP16, the task gate for INT8. A failed gate is
recorded, not hidden.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from common import RESULTS, WORK, machine, save, timed  # noqa: E402

E2 = RESULTS / "e2"
SHAPES = WORK / "shapes"
OUT = WORK / "e3_exports"
SIZE = 160
SPEC = {"format": "coco", "train_source": str(SHAPES / "train.json"),
        "val_source": str(SHAPES / "pool.json"), "image_root": str(SHAPES / "images")}
FORMATS = ("onnx", "openvino", "torchscript", "litert")


def size_of(path: Path) -> int:
    path = Path(path)
    if path.is_dir():
        return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    siblings = [p for p in path.parent.glob(path.stem + ".*") if p.is_file()]
    return sum(p.stat().st_size for p in siblings) or path.stat().st_size


def coco_map(predict) -> dict:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    gt = COCO(str(SHAPES / "test.json"))
    results = []
    for info in gt.dataset["images"]:
        res = predict(str(SHAPES / "images" / info["file_name"]))
        for box, label, score in zip(res.boxes, res.labels, res.scores, strict=True):
            x1, y1, x2, y2 = (float(v) for v in box)
            results.append({"image_id": info["id"], "category_id": int(label) + 1,
                            "bbox": [x1, y1, x2 - x1, y2 - y1], "score": float(score)})
    if not results:
        return {"map50_95": 0.0, "map50": 0.0, "detections": 0}
    ev = COCOeval(gt, gt.loadRes(results), "bbox")
    ev.evaluate(); ev.accumulate(); ev.summarize()
    return {"map50_95": float(ev.stats[0]), "map50": float(ev.stats[1]),
            "detections": len(results)}


def quantize(onnx_path: Path, out: Path) -> Path:
    import onnx
    from onnxruntime.quantization import (CalibrationDataReader, QuantFormat, QuantType,
                                          quantize_static)
    from onnxruntime.quantization.shape_inference import quant_pre_process

    from lmg.tasks import calibration_inputs

    inputs = calibration_inputs(SPEC, SIZE, count=64)
    name = onnx.load(str(onnx_path)).graph.input[0].name

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.items = iter([{name: t.numpy()} for t in inputs])

        def get_next(self):
            return next(self.items, None)

    pre = out.with_name(out.stem + "-pre.onnx")
    quant_pre_process(str(onnx_path), str(pre), skip_symbolic_shape=True)
    quantize_static(str(pre), str(out), Reader(), quant_format=QuantFormat.QDQ,
                    per_channel=True, activation_type=QuantType.QUInt8,
                    weight_type=QuantType.QInt8)
    pre.unlink(missing_ok=True)
    # Keep LOFOP's metadata (class names, letterbox contract) on the INT8 file.
    src, dst = onnx.load(str(onnx_path)), onnx.load(str(out))
    del dst.metadata_props[:]
    dst.metadata_props.extend(src.metadata_props)
    onnx.save(dst, str(out))
    return out


def raw_latency(kind: str, artefact, x: np.ndarray) -> dict:
    if kind == "torch":
        module = artefact
        t = torch.from_numpy(x)
        with torch.inference_mode():
            return timed(lambda _: module(t), [None], warmup=5, runs=50)
    if kind == "ort":
        import onnxruntime as ort

        sess = ort.InferenceSession(str(artefact), providers=["CPUExecutionProvider"])
        name = sess.get_inputs()[0].name
        return timed(lambda _: sess.run(None, {name: x}), [None], warmup=5, runs=50)
    if kind == "openvino":
        import openvino as ov

        compiled = ov.Core().compile_model(str(artefact), "CPU",
                                           {"INFERENCE_PRECISION_HINT": "f32"})
        return timed(lambda _: compiled(x), [None], warmup=5, runs=50)
    raise ValueError(kind)


def stage_times(ckpt: str) -> dict:
    """Wall time of the Validate & Predict -> Error Analysis -> export steps (pool split)."""
    import shutil

    from lofop import LOFOP

    from lmg import analysis
    from lmg.data import load_split
    from lmg.tasks import evaluate_with_records

    pool = {"format": "coco", "train_source": str(SHAPES / "pool.json"),
            "val_source": str(SHAPES / "pool.json"), "image_root": str(SHAPES / "images")}
    times = {}
    start = time.perf_counter()
    model = LOFOP(ckpt, device="cpu")
    dataset = load_split(pool, "val")
    times["load"] = time.perf_counter() - start
    start = time.perf_counter()
    _, records = evaluate_with_records(model, dataset)
    times["evaluate_with_records"] = time.perf_counter() - start
    start = time.perf_counter()
    found = analysis.analyze(records)
    times["analyze"] = time.perf_counter() - start
    start = time.perf_counter()
    for conf in (0.1, 0.2, 0.3, 0.4, 0.5):
        analysis.analyze(records, conf=conf)
    times["threshold_change"] = (time.perf_counter() - start) / 5
    hard = analysis.image_order([f for f in found.findings
                                 if f.kind != analysis.LOW_CONFIDENCE])
    out = OUT / "hard-timing"
    shutil.rmtree(out, ignore_errors=True)
    start = time.perf_counter()
    analysis.export_hard_examples(dataset, hard, out, fmt="coco", summary={})
    times["export_hard_examples"] = time.perf_counter() - start
    times["hard_images"] = len(hard)
    return times


def gate(ckpt: str, written, fmt: str, precision: str) -> dict:
    """The studio's parity gate on one artefact; the report as JSON plus its run time."""
    from lmg import parity

    start = time.perf_counter()
    report = parity.check(ckpt, written, fmt=fmt, precision=precision, data=SPEC,
                          config=parity.ParityConfig(images=16))
    return {**report.to_json(), "seconds": time.perf_counter() - start,
            "summary": report.summary()}


def main() -> None:
    from lofop import LOFOP

    from lmg.tasks import export_model

    torch.set_num_threads(4)
    OUT.mkdir(parents=True, exist_ok=True)
    models = {"lofop-n (student)": json.loads((E2 / "student_seed0.json").read_text())["best"],
              "lofop-s (teacher)": json.loads((E2 / "teacher.json").read_text())["best"]}
    result = {"machine": machine(), "image_size": SIZE, "models": {}}
    x = np.random.default_rng(0).random((1, 3, SIZE, SIZE), dtype=np.float32)
    result["stage_seconds"] = stage_times(models["lofop-n (student)"])
    print("stages", result["stage_seconds"], flush=True)
    for label, ckpt in models.items():
        row = {"checkpoint_mb": Path(ckpt).stat().st_size / 1e6, "exports": {}, "latency": {}}
        stem = label.split()[0]
        for fmt in FORMATS:
            target = OUT / stem / fmt / f"{stem}.{ {'onnx': 'onnx', 'openvino': 'xml', 'torchscript': 'torchscript', 'litert': 'tflite'}[fmt] }"
            start = time.perf_counter()
            try:
                written = export_model(ckpt, fmt=fmt, out=target, fuse=True, half=False,
                                       dynamic=False, device="cpu", data=SPEC,
                                       progress=lambda m: None, parity=False)
                row["exports"][fmt] = {"seconds": time.perf_counter() - start,
                                       "mb": size_of(written) / 1e6, "path": str(written)}
                row["exports"][fmt]["parity"] = gate(ckpt, written, fmt, "fp32")
            except Exception as error:  # noqa: BLE001 - recorded, reported as not measured
                row["exports"][fmt] = {"error": repr(error)[:300]}
            print(label, fmt, row["exports"][fmt], flush=True)
        # OpenVINO FP16 for the size panel.
        start = time.perf_counter()
        try:
            written = export_model(ckpt, fmt="openvino", out=OUT / stem / "fp16" / f"{stem}.xml",
                                   fuse=True, half=True, dynamic=False,
                                   device="cpu", data=SPEC, progress=lambda m: None,
                                   parity=False)
            row["exports"]["openvino_fp16"] = {"seconds": time.perf_counter() - start,
                                               "mb": size_of(written) / 1e6,
                                               "parity": gate(ckpt, written, "openvino", "fp16")}
        except Exception as error:  # noqa: BLE001
            row["exports"]["openvino_fp16"] = {"error": repr(error)[:300]}
        onnx_path = Path(row["exports"]["onnx"]["path"])
        start = time.perf_counter()
        int8 = quantize(onnx_path, OUT / stem / f"{stem}-int8.onnx")
        row["exports"]["onnx_int8"] = {"seconds": time.perf_counter() - start,
                                       "mb": int8.stat().st_size / 1e6, "path": str(int8),
                                       "parity": gate(ckpt, int8, "onnx", "int8")}
        # Accuracy of each artefact, measured identically.
        torch_model = LOFOP(ckpt, device="cpu")
        row["accuracy"] = {
            "pytorch": coco_map(lambda p: torch_model.predict(p, conf=0.05)[0]),
            "onnx_fp32": coco_map(lambda p, m=LOFOP(str(onnx_path)): m.predict(p, conf=0.05)[0]),
            "onnx_int8": coco_map(lambda p, m=LOFOP(str(int8)): m.predict(p, conf=0.05)[0]),
        }
        print(label, row["accuracy"], flush=True)
        fused = LOFOP(ckpt, device="cpu")
        fused.fuse()
        row["latency"]["pytorch_eager"] = raw_latency("torch", torch_model.model.eval(), x)
        row["latency"]["pytorch_fused"] = raw_latency("torch", fused.model.eval(), x)
        row["latency"]["ort_fp32"] = raw_latency("ort", onnx_path, x)
        row["latency"]["ort_int8"] = raw_latency("ort", int8, x)
        if "path" in row["exports"].get("openvino", {}):
            row["latency"]["openvino_fp32"] = raw_latency("openvino",
                                                          row["exports"]["openvino"]["path"], x)
        print(label, {k: round(v["median_ms"], 2) for k, v in row["latency"].items()}, flush=True)
        result["models"][label] = row
        save("e3_export_runtime.json", result)


if __name__ == "__main__":
    main()
