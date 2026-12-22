"""The app's long jobs as plain functions, run in worker processes.

Every function takes ``progress`` as its last keyword argument and reports
through it, as text or as a dict for structured progress (downloads). It
imports nothing from Qt, so :class:`lmg.workers.process.ProcessJob` can run
it in a child process, which Cancel can stop at once: a cancelled download
resumes from its partial file next time; any other job simply ends.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from lmg.data import class_names, dataset_images, load_split

Progress = Callable[[Any], None]

_UNITS = {"b": 1, "kb": 1024, "mb": 1024 ** 2, "gb": 1024 ** 3, "tb": 1024 ** 4}


def parse_size(text: str | None) -> int:
    """``"241 MB"`` -> bytes (0 when unknown)."""
    match = re.fullmatch(r"\s*([\d.]+)\s*([kmgt]?b)\s*", (text or "").lower())
    if not match:
        return 0
    return int(float(match.group(1)) * _UNITS[match.group(2)])


def human_bytes(value: float) -> str:
    """Bytes as text in the largest fitting unit, e.g. ``1536`` -> ``"1.5 KB"``."""
    for unit, size in (("TB", 1024 ** 4), ("GB", 1024 ** 3), ("MB", 1024 ** 2), ("KB", 1024)):
        if value >= size:
            return f"{value / size:.1f} {unit}"
    return f"{int(value)} B"


# -- datasets ---------------------------------------------------------------------------


class _DownloadTracker:
    """Turns LOFOP's per-file download progress into whole-dataset progress."""

    def __init__(self, name: str, splits: tuple[str, ...], root: Any,
                 progress: Progress, interval: float = 0.25) -> None:
        from lofop.data import DATASETS, hub
        from lofop.data.hub import dataset_root

        self.spec = DATASETS.get(name)
        self.progress, self.interval = progress, interval
        base = dataset_root(root)
        dest = base / self.spec.name
        context = hub._BuildContext(self.spec, base, dest, None, False, 1)
        self.files = self.spec.files_for(splits)
        self.labels = [f"{self.spec.name}: {item.path}" for item in self.files]
        self.locals = {context.download_path(self.spec.url(item)): index
                       for index, item in enumerate(self.files)}
        self.sizes = [parse_size(item.size) for item in self.files]
        if not any(self.sizes):
            self.sizes = [int(self.spec.size_gb * 1024 ** 3 / max(len(self.files), 1))] * len(
                self.files)
        self.done: set[int] = set()
        for index, item in enumerate(self.files):
            marker = dest / ".lofop" / (item.path.replace("/", "__") + ".done")
            skip = item.skip_if_exists and (base / item.skip_if_exists).is_file()
            if marker.is_file() or skip:
                self.done.add(index)
        self.current: int | None = None
        self.received = 0
        self.last = 0.0

    def emit(self, phase: str = "download", force: bool = False) -> None:
        now = time.monotonic()
        if not force and now - self.last < self.interval:
            return
        self.last = now
        index = self.current
        done_bytes = sum(self.sizes[i] for i in self.done)
        if index is not None and index not in self.done:
            done_bytes += self.received
        self.progress({
            "kind": "download", "phase": phase,
            "file": self.files[index].path if index is not None else "",
            "index": (index or 0) + 1, "files": len(self.files),
            "received": self.received if index is not None else 0,
            "total": self.sizes[index] if index is not None else 0,
            "done_bytes": done_bytes, "all_bytes": max(sum(self.sizes), 1),
        })

    # hooks ----------------------------------------------------------------------------

    def begin(self, label: str, total: int | None, start: int) -> None:
        self.current = self.labels.index(label) if label in self.labels else None
        if self.current is not None and total:
            self.sizes[self.current] = int(total)
        self.received = int(start)
        self.emit(force=True)

    def update(self, received: int) -> None:
        self.received = int(received)
        self.emit()

    def finish(self, received: int) -> None:
        if self.current is not None:
            self.sizes[self.current] = max(self.sizes[self.current], int(received))
            self.done.add(self.current)
        self.received = int(received)
        self.emit(force=True)

    def extracting(self, archive: Path) -> None:
        index = self.locals.get(Path(archive))
        if index is not None:
            self.current = index
            self.done.add(index)
        self.emit("extracting", force=True)


def download_dataset(name: str, *, root: Any = None, splits: tuple[str, ...] = ("train", "val"),
                     progress: Progress) -> str:
    """Download and prepare a hub dataset, reporting bytes as they arrive.

    LOFOP logs download progress every few seconds; here its progress class
    and archive extraction are wrapped (inside this worker process only) so
    the app can draw a live bar: bytes of the whole dataset, the current
    file, and the extracting / preparing phases.
    """
    from lofop.data import download_dataset as lofop_download
    from lofop.data import hub

    tracker = _DownloadTracker(name, splits, root, progress)
    base_progress, base_extract = hub._Progress, hub.extract_archive
    builders = dict(hub._BUILDERS)

    class Reporting(base_progress):
        def __init__(self, label: str, total: int | None, start: int, *args: Any,
                     **kwargs: Any) -> None:
            super().__init__(label, total, start, *args, **kwargs)
            tracker.begin(label, total, start)

        def update(self, received: int) -> None:
            super().update(received)
            tracker.update(received)

        def done(self, received: int) -> None:
            super().done(received)
            tracker.finish(received)

    def extracting(archive: Any, target: Any) -> Path:
        tracker.extracting(Path(archive))
        return base_extract(archive, target)

    def preparing(builder: Callable) -> Callable:
        def run(*args: Any, **kwargs: Any) -> Any:
            tracker.emit("preparing", force=True)
            return builder(*args, **kwargs)
        return run

    hub._Progress, hub.extract_archive = Reporting, extracting
    hub._BUILDERS.update({key: preparing(value) for key, value in builders.items()})
    try:
        tracker.emit("starting", force=True)
        lofop_download(name, root=root, splits=splits)
    finally:
        hub._Progress, hub.extract_archive = base_progress, base_extract
        hub._BUILDERS.clear()
        hub._BUILDERS.update(builders)
    tracker.emit("done", force=True)
    return name


def check_dataset(data: Any, *, progress: Progress) -> dict[str, Any]:
    """Load every split, validate it and count it."""
    from lofop.data import compute_stats, validate_dataset

    result: dict[str, Any] = {"splits": {}}
    for split in ("train", "val"):
        try:
            dataset = load_split(data, split)
        except KeyError:
            continue
        progress(f"{split}: {len(dataset.samples)} images, validating…")
        report = validate_dataset(dataset)
        stats = compute_stats(dataset)
        result["splits"][split] = {"report": report, "stats": stats}
        result.setdefault("class_names", class_names(dataset))
    if "train" not in result["splits"]:
        raise ValueError("the dataset has no train split")
    return result


def render_preview(data: Any, names: list[str], out: str | Path, strong: bool, *,
                   progress: Progress) -> Path:
    """An augmented training batch with its targets, as one image."""
    from lofop import LOFOP

    progress("rendering a training batch")
    # Rendering a batch runs no network: the CPU is fine and leaves the GPU free.
    model = LOFOP("lofop-n", device="cpu", class_names=names or None)
    return Path(model.preview_batch(data=data, output_path=out, strong_augment=strong))


# -- models -----------------------------------------------------------------------------


def environment(*, progress: Progress | None = None) -> dict[str, Any]:
    """Versions and CUDA status as a worker process sees them (the self-test)."""
    import platform

    import lofop
    import torch

    if progress is not None:
        progress("worker started")
    return {
        "python": platform.python_version(), "lofop": lofop.__version__,
        "torch": torch.__version__, "torch_cuda": torch.version.cuda,
        "cuda_available": bool(torch.cuda.is_available()),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }


def checkpoint_info(path: str | Path, *, progress: Progress | None = None) -> dict[str, Any]:
    """What a checkpoint holds: variant, classes, image size, epoch, metric, fused."""
    import torch

    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError(f"{Path(path).name} is not a LOFOP checkpoint")
    record = payload.get("lofop") or (payload.get("extra") or {}).get("lofop")
    if not record:
        raise ValueError(f"{Path(path).name} does not record its architecture")
    metric = payload.get("metric", payload.get("best_metric"))
    return {
        "path": str(path), "variant": str(record.get("model_name") or "?"),
        "class_names": list(record.get("class_names") or []),
        "image_size": int(record.get("image_size") or 640),
        "fused": bool(record.get("fused")),
        "epoch": (int(payload["epoch"]) + 1) if "epoch" in payload else None,
        "metric": (float(metric) if isinstance(metric, (int, float))
                   and metric > float("-inf") else None),
    }


def evaluate_with_records(model: Any, dataset: Any, *, batch_size: int = 8,
                          progress: Progress | None = None) -> tuple[Any, list]:
    """COCO metrics plus every image's predictions, from one pass over ``dataset``.

    Runs the loop of LOFOP's ``Detector.evaluate`` (same letterboxed loader,
    the same lowered score threshold, the same ``evaluate_detections``), so the
    metrics are identical, and keeps the predictions it otherwise discards:
    mapped back to original image pixels, as :class:`lmg.analysis.ImageRecord`
    with the sample's ground truth, for error analysis. Predictions under
    :data:`lmg.analysis.SCORE_FLOOR` are not kept.
    """
    import numpy as np
    import torch
    from lofop.ops import letterbox_geometry
    from lofop.training import DetectionTorchDataset, evaluate_detections, evaluation_threshold
    from lofop.training.torch_data import detection_collate
    from torch.utils.data import DataLoader

    from lmg.analysis import SCORE_FLOOR, ImageRecord

    size = int(model.image_size)
    torch_data = DetectionTorchDataset(dataset, image_size=size)
    loader = DataLoader(torch_data, batch_size=batch_size, collate_fn=detection_collate)
    class_index = torch_data.class_index
    dtype = getattr(model, "dtype", torch.float32)
    predictions, targets, records = [], [], []
    with torch.inference_mode(), evaluation_threshold(model.model):
        for images, batch_targets in loader:
            for result in model.model.predict(images.to(model.device, dtype=dtype)):
                predictions.append({k: v.float().cpu() if v.is_floating_point() else v.cpu()
                                    for k, v in result.items()})
            targets.extend(batch_targets)
            if progress is not None:
                progress(f"evaluated {len(targets)}/{len(torch_data)} images")
    for index, (sample, prediction) in enumerate(zip(dataset.samples, predictions,
                                                      strict=True)):
        scale, _, _, pad_left, pad_top = letterbox_geometry(int(sample.width),
                                                            int(sample.height), size)
        scores = prediction["scores"].numpy()
        keep = scores >= SCORE_FLOOR
        boxes = prediction["boxes"].numpy()[keep].astype(np.float64)
        boxes[:, [0, 2]] = (boxes[:, [0, 2]] - pad_left) / scale
        boxes[:, [1, 3]] = (boxes[:, [1, 3]] - pad_top) / scale
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, sample.width)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, sample.height)
        truth = [a for a in sample.annotations
                 if a.bbox[2] > a.bbox[0] and a.bbox[3] > a.bbox[1]]
        records.append(ImageRecord(
            index=index, image=str(dataset.image_path(sample)), width=int(sample.width),
            height=int(sample.height), gt_boxes=[a.bbox for a in truth],
            gt_labels=[class_index[a.category_id] for a in truth], pred_boxes=boxes,
            pred_scores=scores[keep], pred_labels=prediction["labels"].numpy()[keep]))
    return evaluate_detections(predictions, targets), records


def evaluate(path: str, data: Any, device: str, teacher: str | None, *,
             progress: Progress) -> dict[str, Any]:
    """``model.evaluate()``, optionally with the teacher scored alongside.

    For LOFOP's own models the result also carries ``records``: each val
    image's ground truth and predictions, for the Error Analysis panel.
    Other models (no ``predict`` on the network) are evaluated as before,
    with ``records`` ``None``.
    """
    from lofop import LOFOP

    progress(f"loading {Path(path).name} on {device}")
    model = LOFOP(path, device=device)
    progress("evaluating on the val split")
    records = None
    if hasattr(getattr(model, "model", None), "predict") and hasattr(model, "image_size"):
        metrics, records = evaluate_with_records(model, load_split(data, "val"),
                                                 progress=progress)
    else:
        metrics = model.evaluate(data)
    names = list(model.class_names)
    result: dict[str, Any] = {"metrics": metrics, "names": names, "rows": None,
                              "records": records}
    if teacher:
        from lmg.distill import TeacherGuide, comparison_rows, evaluate_teacher

        progress(f"scoring teacher {teacher} on the same images")
        guide = TeacherGuide(teacher, names, device=device)
        teacher_metrics = evaluate_teacher(guide, load_split(data, "val"), model.image_size)
        result["rows"] = comparison_rows(metrics, teacher_metrics)
    return result


#: How ``lofop.utils.benchmark_model`` times a model (its ``measure_fps``); recorded
#: with every benchmark so a number never travels without its protocol.
TIMING_PROTOCOL = {
    "batch": 1, "warmup": 3, "iterations": 10, "statistic": "median",
    "input": "random tensor at the model's input size",
    "timed": "network forward only: no image decoding, pre-processing, box decoding or NMS",
    "precision": "fp32",
}


def _network(model: Any) -> Any:
    """The PyTorch network of a LOFOP model or of one of its pretrained adapters."""
    if hasattr(model, "hf_model"):  # RT-DETR, D-FINE
        return model.hf_model
    if hasattr(model, "rf_model"):  # RF-DETR: wrapper -> its model -> the module
        return model.rf_model.model.model
    return model.model


def benchmark(path: str, image_size: int | None = None, *, progress: Progress, data: Any = None,
              class_names: list[str] | None = None, device: str = "cpu") -> dict[str, Any]:
    """Parameters, FLOPs, speed, size and accuracy of a checkpoint.

    ``image_size`` ``None`` (the Dashboard's choice) times the model at its own
    input size, the size it was trained and is evaluated at; 640 when the
    checkpoint does not say.

    Speed and size come from ``benchmark_model``. With ``data`` (a dataset
    with a val split) the model is also evaluated on ``device`` and the result
    carries ``map50`` / ``map50_95``; without it, or when the dataset's classes
    are not the model's (``class_names``), they are ``None`` and
    ``accuracy_note`` says why.
    """
    from lofop import LOFOP
    from lofop.utils import benchmark_model

    progress(f"loading {path}")
    model = LOFOP(path, device="cpu")
    if not image_size:
        image_size = int(getattr(model, "image_size", None) or 640)
    progress(f"counting FLOPs and timing at {image_size} px (CUDA when present)")
    report = benchmark_model(_network(model), getattr(model, "name", path), image_size=image_size)
    import torch

    protocol = dict(TIMING_PROTOCOL, image_size=int(image_size),
                    cpu_threads=torch.get_num_threads(),
                    cuda_device=(torch.cuda.get_device_name(0) if torch.cuda.is_available()
                                 else None))
    result = {"name": path, "parameters": report.parameters, "flops": report.flops,
              "gpu_fps": report.gpu_fps, "cpu_fps": report.cpu_fps,
              "size_mb": report.size_mb, "int8_mb": report.parameters / 1e6,
              "int8_mb_estimated": True,  # one byte per parameter, not a measured file
              "protocol": protocol,
              "map50": None, "map50_95": None, "accuracy_note": "no validation dataset loaded"}
    if data is None:
        return result
    if class_names is not None and list(class_names) != list(model.class_names):
        result["accuracy_note"] = ("the selected dataset's classes are not this model's, so "
                                   "mAP would be meaningless")
        return result
    progress(f"evaluating on the val split ({device})")
    scored = LOFOP(path, device=device) if device != "cpu" else model
    metrics = scored.evaluate(data)
    result.update(map50=float(metrics.map50), map50_95=float(metrics.map50_95),
                  accuracy_note="")
    return result


def calibration_inputs(data: Any, image_size: int, count: int = 64) -> list:
    """Letterboxed ``(1, 3, S, S)`` tensors from the dataset, for INT8 calibration."""
    from lofop.training.torch_data import letterbox_image
    from PIL import Image

    try:
        dataset = load_split(data, "val")
    except KeyError:
        dataset = load_split(data, "train")
    inputs = []
    for path in dataset_images(dataset, count):
        with Image.open(path) as image:
            tensor, _ = letterbox_image(image, image_size)
        inputs.append(tensor.unsqueeze(0))
    return inputs


def export_model(path: str, *, fmt: str, out: Path, fuse: bool, half: bool, int8: bool,
                 dynamic: bool, device: str, data: Any, progress: Progress,
                 parity: bool = True, parity_images: int = 16) -> Path:
    """Load, optionally fuse, export one checkpoint, and run the parity gate.

    The gate (:mod:`lmg.parity`) compares the written file with the unfused
    checkpoint on ``parity_images`` images of ``data`` and saves its report
    as ``<file>.parity.json``; a failed gate fails the export.
    """
    from lofop import LOFOP

    from lmg.data import Forwarding

    progress(f"loading {Path(path).name} on {device}")
    model = LOFOP(path, device=device)
    if fuse:
        progress("fusing conv + batch-norm (and re-parameterising) for inference")
        model.fuse()
    kwargs: dict[str, Any] = {"format": fmt}
    if fmt in ("tensorrt", "openvino"):
        kwargs["half"] = half
    if fmt == "tensorrt" and int8:
        if data is None:
            raise ValueError("INT8 needs calibration images: choose a dataset in Datasets")
        progress("collecting calibration images")
        kwargs.update(int8=True, calibration_inputs=calibration_inputs(data, model.image_size))
    if fmt in ("onnx", "openvino"):
        kwargs["dynamic"] = dynamic
    progress(f"exporting to {fmt}")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with Forwarding("lofop", progress):
        written = model.export(out, **kwargs)
    progress(f"wrote {written}")
    if parity:
        from lmg import parity as gate

        report = gate.check(path, written, fmt=fmt,
                            precision=gate.precision_of(fmt, half=half, int8=int8), data=data,
                            config=gate.ParityConfig(images=parity_images), progress=progress)
        progress(f"parity report: {gate.save(report, written)}")
        if report.passed is False:
            raise ValueError(report.summary())
    return Path(written)


def publish(path: str, *, variant: str | None, image_size: int | None, out_dir: Path,
            repo: str, token: str, upload: bool, progress: Progress) -> dict[str, Any]:
    """Fused ``.pt`` + ``.onnx`` with SHA-256 sums, optionally uploaded."""
    from lofop.weights import build_release, update_manifest, upload_release

    release = build_release(path, out_dir, variant=variant or None,
                            image_size=image_size or None, fuse=True, progress=progress)
    manifest = update_manifest(release, Path(out_dir) / "weights.json", repo=repo)
    progress(f"checksums recorded in {manifest}")
    urls: list[str] = []
    if upload:
        urls = upload_release(release, repo, token=token or None, progress=progress)
    return {"release": release, "manifest": manifest, "urls": urls}
