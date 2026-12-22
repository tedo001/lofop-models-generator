"""Export parity gate: does an exported model behave like the PyTorch model?

Every backend is fed the same letterboxed images and decoded by the same
code (LOFOP's torch-free :class:`lofop.runtime.Detector`), so a difference
can only come from the backend. Two gates, chosen by precision:

* **Numeric** (FP32, FP16): the largest scaled difference between the
  backend's raw graph outputs and PyTorch's (absolute up to magnitude 1,
  relative above it, as LOFOP's own ONNX check) must not exceed the tolerance
  for that precision, *and* the detections must agree both ways: every
  PyTorch detection has a same-class backend detection with IoU at least
  ``match_iou``, and every backend detection has such a PyTorch partner (an
  unmatched one is reported as *extra*).
* **Task-level** (INT8): raw outputs of a quantised graph are not expected
  to match to 1e-3, so the gate checks behaviour instead: the two-way match
  rate ``2 * matched / (n_pytorch + n_backend)`` must reach
  ``min_match_rate`` and, when the images carry labels, the mAP@50-95 drop
  must not exceed ``max_map_drop``.

A detection whose score lies within the numeric tolerance of the score
threshold can appear on one side only through rounding; it is counted as
*borderline*, reported, and not held against the numeric gate.

The reference is the unfused PyTorch checkpoint. The number of images used
is part of every report. Qt-free: runs in worker processes.
"""

from __future__ import annotations

import json
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

#: Raw-output tolerance per precision for the numeric gate.
NUMERIC_TOLERANCE = {"fp32": 1e-3, "fp16": 1e-2}

#: Backends the gate can run on this machine, and the precision of each format.
RUNNABLE = ("onnx", "openvino", "torchscript", "litert")


@dataclass
class ParityConfig:
    """Settings of the gate (the defaults are the studio's)."""

    images: int = 16
    score_threshold: float = 0.25
    match_iou: float = 0.9
    fp32_tolerance: float = NUMERIC_TOLERANCE["fp32"]
    fp16_tolerance: float = NUMERIC_TOLERANCE["fp16"]
    min_match_rate: float = 0.9
    max_map_drop: float = 0.01


@dataclass
class ParityReport:
    """What the gate measured, and whether the export passed."""

    backend: str
    precision: str
    gate: str  # "numeric", "task" or "skipped"
    images: int
    image_source: str
    passed: bool | None  # None: skipped, or inconclusive (nothing to compare)
    reasons: list[str] = field(default_factory=list)
    max_diff: float | None = None
    tolerance: float | None = None
    reference_detections: int = 0
    backend_detections: int = 0
    matched: int = 0
    missing: int = 0
    extra: int = 0
    borderline: int = 0
    match_rate: float | None = None
    map_reference: float | None = None
    map_backend: float | None = None
    map_drop: float | None = None
    config: dict[str, Any] = field(default_factory=dict)

    def summary(self) -> str:
        """One line for the log."""
        if self.gate == "skipped":
            return f"parity check skipped for {self.backend}: {'; '.join(self.reasons)}"
        verdict = {True: "passed", False: "FAILED", None: "INCONCLUSIVE"}[self.passed]
        head = (f"parity {verdict} ({self.backend}, "
                f"{self.precision}, {self.gate} gate, {self.images} images from "
                f"{self.image_source})")
        parts = []
        if self.max_diff is not None:
            parts.append(f"max diff {self.max_diff:.2e} (limit {self.tolerance:.0e})")
        parts.append(f"detections {self.reference_detections} PyTorch / "
                     f"{self.backend_detections} backend, {self.matched} matched, "
                     f"{self.missing} missing, {self.extra} extra"
                     + (f", {self.borderline} borderline" if self.borderline else ""))
        if self.match_rate is not None:
            parts.append(f"match rate {self.match_rate:.3f}")
        if self.map_drop is not None:
            parts.append(f"mAP@50-95 {self.map_reference:.4f} -> {self.map_backend:.4f} "
                         f"(drop {self.map_drop:+.4f})")
        text = f"{head}: " + "; ".join(parts)
        return text + (f". {'; '.join(self.reasons)}" if self.reasons else "")

    def to_json(self) -> dict[str, Any]:
        """The report as a JSON-ready dict (the content of ``<file>.parity.json``)."""
        return asdict(self)


# -- backends -----------------------------------------------------------------------


class _Session:
    """Looks like an onnxruntime session to :class:`lofop.runtime.Detector`."""

    def __init__(self, run: Any, names: tuple[str, ...]) -> None:
        self._fn, self.names = run, names
        self.feed: Any = None  # the last batch run, and its outputs
        self.last: dict[str, Any] = {}

    def run(self, names: list[str], feed: dict[str, Any]) -> list[Any]:
        import numpy as np

        self.feed = np.ascontiguousarray(next(iter(feed.values())), dtype=np.float32)
        self.last = self._fn(self.feed)
        return [self.last[name] for name in names]


def backend_runner(fmt: str, path: str | Path, names: tuple[str, ...]) -> Any:
    """``run(batch) -> {output name: array}`` for an exported file."""
    import numpy as np

    path = str(path)
    if fmt == "onnx":
        import onnxruntime

        session = onnxruntime.InferenceSession(path, providers=["CPUExecutionProvider"])
        source = session.get_inputs()[0].name
        out = [o.name for o in session.get_outputs()]
        return lambda x: dict(zip(out, session.run(None, {source: x}), strict=True))
    if fmt == "openvino":
        import openvino

        compiled = openvino.Core().compile_model(path, "CPU",
                                                 {"INFERENCE_PRECISION_HINT": "f32"})
        ports = [(next(iter(o.get_names()), names[i]), o)
                 for i, o in enumerate(compiled.outputs)]
        return lambda x: {name: np.asarray(compiled(x)[port]) for name, port in ports}
    if fmt == "torchscript":
        import torch

        module = torch.jit.load(path)

        def run_torchscript(x: Any) -> dict[str, Any]:
            with torch.inference_mode():
                output = module(torch.from_numpy(np.ascontiguousarray(x)))
            output = output if isinstance(output, (tuple, list)) else (output,)
            return {n: t.numpy() for n, t in zip(names, output, strict=True)}
        return run_torchscript
    if fmt == "litert":
        try:
            from ai_edge_litert.interpreter import Interpreter
        except ImportError:  # older installs ship the interpreter with TensorFlow
            from tensorflow.lite.python.interpreter import Interpreter
        runner = Interpreter(model_path=path).get_signature_runner()

        def run_litert(x: Any) -> dict[str, Any]:
            result = runner(args_0=np.ascontiguousarray(x, dtype=np.float32))
            # litert-torch names the graph outputs output_0, output_1, ... in the
            # order the exported module returns them.
            return {name: np.asarray(result[f"output_{i}"]) for i, name in enumerate(names)}
        return run_litert
    raise ValueError(f"no parity runner for {fmt!r}")


def _reference_runner(wrapper: Any) -> Any:
    import torch

    def run_torch(x: Any) -> dict[str, Any]:
        with torch.inference_mode():
            output = wrapper(torch.from_numpy(x.copy()))
        output = output if isinstance(output, tuple) else (output,)
        return {n: t.float().numpy() for n, t in zip(wrapper.output_names, output, strict=True)}
    return run_torch


def _max_scaled_diff(wrapper: Any, batch: Any, actual: dict[str, Any]) -> float:
    """LOFOP's check: absolute up to magnitude 1, relative above it."""
    import torch
    from lofop.deploy.onnx_export import scaled_difference

    values = [actual[name] for name in wrapper.output_names]
    with torch.inference_mode():
        expected = wrapper.reference(torch.from_numpy(batch.copy()), values)
    return max((float(scaled_difference(want, torch.from_numpy(got.astype("float32"))))
                if want.numel() else 0.0) for want, got in zip(expected, values, strict=True))


# -- matching -----------------------------------------------------------------------


def _iou(a: Any, b: Any) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match_detections(reference: Any, backend: Any, *, iou: float) -> tuple[int, list, list]:
    """Greedy two-way, same-class matching by descending reference score.

    Returns ``(matched, unmatched reference indices, unmatched backend indices)``.
    """
    order = sorted(range(len(reference.scores)), key=lambda i: -float(reference.scores[i]))
    free = set(range(len(backend.scores)))
    matched, missing = 0, []
    for i in order:
        best, best_iou = None, iou
        for j in free:
            if int(backend.labels[j]) != int(reference.labels[i]):
                continue
            value = _iou(reference.boxes[i], backend.boxes[j])
            if value >= best_iou:
                best, best_iou = j, value
        if best is None:
            missing.append(i)
        else:
            free.discard(best)
            matched += 1
    return matched, missing, sorted(free)


# -- the gate -----------------------------------------------------------------------


def _images(data: Any, count: int) -> tuple[list[Any], list[Any] | None, str]:
    """Up to ``count`` real images (with labels), or random inputs without a dataset."""
    if data is None:
        import numpy as np

        rng = np.random.default_rng(0)
        pixels = [rng.integers(0, 256, (480, 640, 3), dtype=np.uint8) for _ in range(count)]
        return pixels, None, "random images (no dataset chosen)"
    from lofop.training import DetectionTorchDataset

    from lmg.data import load_split

    try:
        dataset, split = load_split(data, "val"), "val"
    except KeyError:
        dataset, split = load_split(data, "train"), "train"
    index = DetectionTorchDataset(dataset, image_size=32).class_index
    images, truth = [], []
    for sample in dataset.samples[:count]:
        images.append(str(dataset.image_path(sample)))
        kept = [a for a in sample.annotations if a.bbox[2] > a.bbox[0] and a.bbox[3] > a.bbox[1]]
        truth.append(([list(a.bbox) for a in kept], [index[a.category_id] for a in kept]))
    return images, truth, f"the dataset's {split} split"


def _map(results: list[Any], truth: list[Any]) -> float:
    import torch
    from lofop.training import evaluate_detections

    predictions = [{"boxes": torch.as_tensor(r.boxes, dtype=torch.float32).reshape(-1, 4),
                    "scores": torch.as_tensor(r.scores, dtype=torch.float32).reshape(-1),
                    "labels": torch.as_tensor(r.labels, dtype=torch.long).reshape(-1)}
                   for r in results]
    targets = [{"boxes": torch.as_tensor(b, dtype=torch.float32).reshape(-1, 4),
                "labels": torch.as_tensor(lab, dtype=torch.long).reshape(-1)} for b, lab in truth]
    return float(evaluate_detections(predictions, targets).map50_95)


def precision_of(fmt: str, *, half: bool = False) -> str:
    """The precision an export runs at: ``fp16`` or ``fp32``."""
    return "fp16" if half and fmt == "openvino" else "fp32"


def check(checkpoint: str | Path, exported: str | Path, *, fmt: str, precision: str = "fp32",
          data: Any = None, config: ParityConfig | None = None,
          progress: Any = None) -> ParityReport:
    """Run the gate for one exported file against its unfused checkpoint."""
    from lofop import LOFOP
    from lofop.deploy.onnx_export import as_export_module, export_onnx
    from lofop.runtime import Detector

    cfg = config or ParityConfig()
    say = progress or (lambda message: None)
    common = dict(backend=fmt, precision=precision, config=asdict(cfg))
    if fmt not in RUNNABLE:
        return ParityReport(gate="skipped", images=0, image_source="", passed=None,
                            reasons=[f"the gate has no runtime for {fmt} files"], **common)
    model = LOFOP(str(checkpoint), device="cpu")
    wrapper = as_export_module(model.model).cpu().eval()
    names = tuple(wrapper.output_names)
    images, truth, source = _images(data, cfg.images)
    say(f"parity: comparing {fmt} ({precision}) with PyTorch on {len(images)} {source}")
    with tempfile.TemporaryDirectory() as tmp:
        # A reference graph gives the decoder its contract (task, layout,
        # preprocessing); its session is replaced, so it is never run.
        contract = export_onnx(model.model, Path(tmp) / "contract.onnx",
                               image_size=int(model.image_size), verify=False)
        options = dict(score_threshold=cfg.score_threshold, image_size=int(model.image_size))
        reference = Detector(contract, **options)
        candidate = Detector(contract, **options)
    reference._session = _Session(_reference_runner(wrapper), names)
    candidate._session = backend_session = _Session(backend_runner(fmt, exported, names), names)

    numeric = precision in ("fp32", "fp16")
    tolerance = cfg.fp32_tolerance if precision == "fp32" else cfg.fp16_tolerance
    report = ParityReport(gate="numeric" if numeric else "task", images=len(images),
                          image_source=source, passed=None,
                          tolerance=tolerance if numeric else None, **common)
    ref_results, out_results, max_diff = [], [], 0.0
    for image in images:
        out = candidate.predict_results(image)
        ref = reference.predict_results(image)
        if numeric:
            max_diff = max(max_diff, _max_scaled_diff(wrapper, backend_session.feed,
                                                      backend_session.last))
        matched, missing, extra = match_detections(ref, out, iou=cfg.match_iou)
        near = tolerance if numeric else 0.0
        borderline = (sum(abs(float(ref.scores[i]) - cfg.score_threshold) <= near
                          for i in missing)
                      + sum(abs(float(out.scores[j]) - cfg.score_threshold) <= near
                            for j in extra))
        report.reference_detections += len(ref.scores)
        report.backend_detections += len(out.scores)
        report.matched += matched
        report.missing += len(missing)
        report.extra += len(extra)
        report.borderline += borderline
        ref_results.append(ref)
        out_results.append(out)
    total = report.reference_detections + report.backend_detections
    report.match_rate = 2 * report.matched / total if total else 1.0
    if truth is not None:
        report.map_reference = _map(ref_results, truth)
        report.map_backend = _map(out_results, truth)
        report.map_drop = report.map_reference - report.map_backend
    if numeric:
        report.max_diff = max_diff
        if max_diff > tolerance:
            report.reasons.append(f"raw outputs differ by {max_diff:.2e} > {tolerance:.0e}")
        unexplained = report.missing + report.extra - report.borderline
        if unexplained > 0:
            report.reasons.append(f"{report.missing} PyTorch detections have no backend partner "
                                  f"and {report.extra} backend detections have no PyTorch "
                                  f"partner at IoU {cfg.match_iou}")
    else:
        if report.match_rate < cfg.min_match_rate:
            report.reasons.append(f"two-way match rate {report.match_rate:.3f} < "
                                  f"{cfg.min_match_rate}")
        if report.map_drop is not None and report.map_drop > cfg.max_map_drop:
            report.reasons.append(f"mAP@50-95 drops by {report.map_drop:.4f} > "
                                  f"{cfg.max_map_drop}")
        if report.map_drop is None:
            report.reasons.append("no labelled images: mAP drop not checked")
    report.passed = not any(r for r in report.reasons if not r.startswith("no labelled"))
    if not numeric and report.reference_detections == 0:
        # Nothing to match and no mAP to lose: the task gate cannot judge this model.
        report.reasons.append(f"inconclusive: PyTorch made no detections at score >= "
                              f"{cfg.score_threshold} on these images, so the task gate had "
                              f"nothing to compare")
        report.passed = None
    say(report.summary())
    return report


def save(report: ParityReport, exported: str | Path) -> Path:
    """Write the report next to the export as ``<file>.parity.json``."""
    path = Path(str(exported) + ".parity.json")
    path.write_text(json.dumps(report.to_json(), indent=1), encoding="utf-8")
    return path
