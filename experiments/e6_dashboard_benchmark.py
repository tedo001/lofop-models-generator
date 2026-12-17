"""E6: the Live Dashboard's Benchmark row for the E2 student (seed 0) and teacher,
and the same timing for the pretrained COCO adapters of E1.

Calls ``lmg.tasks.benchmark`` (the function the Benchmark card runs in its
worker process) on each checkpoint at its own input size (160 px), with the
shapes-hard test split as the dataset, so the paper's table and the Dashboard
screenshot show the same model measured the same way. The timing protocol is
recorded with every row.

The COCO adapters are timed with the same function the Benchmark card uses,
``lofop.utils.benchmark_model`` (batch 1, random input at the model's size,
3 warm-up runs, median of 10, forward pass only, FP32), so every row of the
paper's benchmark table has one protocol; their accuracy comes from E1 and
their end-to-end ``predict`` latency from E1b. ``gpu_benchmark.py`` times the
same rows on a CUDA GPU.
"""

from __future__ import annotations

import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(__file__))
from common import RESULTS, WORK, machine, save, torch_module  # noqa: E402
from shapes_hard import CLASSES  # noqa: E402

SHAPES = WORK / "shapes"
COCO_MODELS = ("rtdetr-r18", "rtdetr-v2-s", "dfine-n", "dfine-s", "rfdetr-nano")
TEST = {"format": "coco", "train_source": str(SHAPES / "test.json"),
        "val_source": str(SHAPES / "test.json"), "image_root": str(SHAPES / "images")}


def main() -> None:
    from lmg.tasks import benchmark

    torch.set_num_threads(int(os.environ.get("E6_THREADS", "4")))
    out = {"machine": machine(), "dataset": "shapes-hard test split (200 images)", "rows": {}}
    for key, stage in (("student", "student_seed0"), ("teacher", "teacher")):
        best = json.loads((RESULTS / "e2" / f"{stage}.json").read_text())["best"]
        row = benchmark(best, None, progress=lambda m: None, data=TEST,
                        class_names=list(CLASSES), device="cpu")
        row["stage"] = stage
        out["rows"][key] = row
        print(key, {k: row[k] for k in ("parameters", "flops", "cpu_fps", "size_mb", "map50",
                                        "map50_95")}, flush=True)
    from lmg.tasks import TIMING_PROTOCOL
    from lofop import LOFOP
    from lofop.utils import benchmark_model

    out["coco"] = {}
    for name in os.environ.get("E6_COCO", ",".join(COCO_MODELS)).split(","):
        if not name:
            continue
        model = LOFOP(name, device="cpu")
        size = int(getattr(model, "image_size", 640))
        report = benchmark_model(torch_module(model), name, image_size=size)
        out["coco"][name] = {"image_size": size, "cpu_fps": report.cpu_fps,
                             "gpu_fps": report.gpu_fps, "parameters": report.parameters,
                             "flops": report.flops,
                             "protocol": dict(TIMING_PROTOCOL, image_size=size,
                                              cpu_threads=torch.get_num_threads())}
        print(name, {k: out["coco"][name][k] for k in ("image_size", "cpu_fps")}, flush=True)
        del model
    save("e6_dashboard_benchmark.json", out)


if __name__ == "__main__":
    main()
