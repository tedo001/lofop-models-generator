"""Helpers for the Colab notebooks: datasets, class stages, training, saving, prediction.

Everything here is headless and imports PyTorch, LOFOP and IPython only inside
the functions that need them, so ``import lmg.colab`` stays cheap. The simple
notebook (``notebooks/lofop_simple_colab.ipynb``) calls these functions, one
step per cell:

* :func:`load_source` reads coco128, COCO val2017, a Kaggle dataset, an
  uploaded zip or a folder (COCO, YOLO or Pascal VOC) into train/val splits.
* :func:`class_plan` and :func:`stage_split` grow the classes stage by stage:
  stage 1 trains the first ``per_stage`` classes, every fine-tune adds the next
  ``per_stage`` (10, 20, 30 ...).
* :class:`EpochPrinter` prints one line per epoch (every loss term, the
  validation metrics, the learning rate) and keeps the rows for the graphs.
* :func:`save_pt` writes one ``.pt`` file per stage, for native models and
  adapters alike, and :func:`load_pt` reads it back (an exported ``.onnx``
  loads for prediction).
* :func:`add_classes` gives a native model a head for more classes and keeps
  every weight that fits, including the rows of the classes it already knew.
"""

from __future__ import annotations

import base64
import copy
import io
import json
import random
import re
import shutil
import subprocess
import sys
import time
import zipfile
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

#: Dataset menu of the notebook.
SOURCES = ("coco128", "COCO val2017 (5k images, ~1 GB download)", "Kaggle dataset",
           "upload a zip", "folder in Colab or Drive")

#: Families trained by the notebook: LOFOP-native models and the trainable adapters.
NATIVE_FAMILIES = ("lofop", "lf-detr", "lofop-v1")
ADAPTER_FAMILIES = ("rtdetr", "rfdetr", "dfine")

#: Marks a .pt written by :func:`save_pt` that holds an adapter's weight files.
ADAPTER_PT = "lmg-adapter-weights"

IMAGE_TYPES = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
SPLITS = (("train", ("train", "training")), ("val", ("valid", "val", "validation", "test")))


def in_colab() -> bool:
    try:
        import google.colab  # noqa: F401
    except ImportError:
        return False
    return True


def _display(obj: Any) -> None:
    try:
        from IPython.display import display
    except ImportError:  # plain Python: nothing to show
        return
    display(obj)


def _show_image(path: str | Path, width: int = 520) -> None:
    try:
        from IPython.display import Image
    except ImportError:
        return
    _display(Image(filename=str(path), width=width))


# ----------------------------------------------------------------------------- models


def model_names() -> dict[str, list[str]]:
    """{"native": [...], "adapter": [...]}: the models the notebook can train."""
    from lofop import list_models

    zoo = list_models()
    return {"native": [n for f in NATIVE_FAMILIES for n in zoo.get(f, [])],
            "adapter": [n for f in ADAPTER_FAMILIES for n in zoo.get(f, [])]}


def is_adapter(model: Any) -> bool:
    from lofop.models.adapters import DetrModel

    return isinstance(model, DetrModel)


def build_model(name: str, class_names: Sequence[str], image_size: int, device: str) -> Any:
    """A model to train on ``class_names``.

    Native models start with a head for these classes. Adapters start from
    their published COCO weights; ``train()`` rebuilds their class head and
    keeps the rows of the classes both share.
    """
    from lofop import LOFOP

    names = model_names()
    if name in names["adapter"]:
        return LOFOP(name, device=device)
    if name not in names["native"]:
        raise ValueError(f"{name!r} is not trainable here; choose one of "
                         f"{names['native'] + names['adapter']}")
    return LOFOP(name, class_names=list(class_names), image_size=int(image_size), device=device)


def check_task(model: Any, dataset: Any) -> None:
    """Segmentation needs masks and pose needs keypoints in the dataset."""
    task = getattr(model, "task", "detect")
    annotations = [a for s in dataset.samples for a in s.annotations]
    if task == "segment" and not any(a.segmentation for a in annotations):
        raise ValueError(f"{model.name} is a segmentation model but the dataset has no masks")
    if task == "pose" and not any(a.keypoints for a in annotations):
        raise ValueError(f"{model.name} is a pose model but the dataset has no keypoints")


# ----------------------------------------------------------------------------- datasets


def class_names_of(dataset: Any) -> list[str]:
    return [c.name for c in sorted(dataset.categories, key=lambda c: c.id)]


def random_split(dataset: Any, val_fraction: float = 0.2, seed: int = 0) -> tuple[Any, Any]:
    """(train, val) of a dataset with one split: ``val_fraction`` of the images held out."""
    from lofop.data import Dataset

    samples = list(dataset.samples)
    random.Random(seed).shuffle(samples)
    cut = max(1, int(round(len(samples) * val_fraction)))
    parts = []
    for split, chunk in (("train", samples[cut:]), ("val", samples[:cut])):
        part = Dataset(f"{dataset.name}-{split}", list(dataset.categories),
                       image_root=dataset.image_root)
        for sample in chunk:
            part.add_sample(sample)
        parts.append(part)
    return parts[0], parts[1]


def _depth(path: Path) -> int:
    return len(path.parts)


def _split_dirs(root: Path) -> dict[str, Path]:
    found: dict[str, Path] = {}
    for split, aliases in SPLITS:
        for alias in aliases:
            hits = sorted((p for p in root.rglob(alias) if p.is_dir()
                           and p.parent.name not in ("images", "labels")), key=_depth)
            if hits:
                found[split] = hits[0]
                break
    return found


def _yolo_names(root: Path) -> list[str] | None:
    import yaml

    for path in sorted(root.rglob("*.yaml"), key=_depth):
        try:
            names = (yaml.safe_load(path.read_text()) or {}).get("names")
        except Exception:  # noqa: BLE001 - not a dataset yaml
            continue
        if names:
            return [str(names[k]) for k in sorted(names)] if isinstance(names, dict) else \
                [str(n) for n in names]
    for path in sorted(root.rglob("classes.txt"), key=_depth):
        return [line.strip() for line in path.read_text().splitlines() if line.strip()]
    return None


def _yolo_split(images: Path, labels: Path, names: list[str], staging: Path) -> Any:
    """LOFOP's YOLO reader wants <root>/classes.txt, images/ and labels/: link them there."""
    from lofop.data import load_dataset

    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    (staging / "images").symlink_to(images.resolve(), target_is_directory=True)
    (staging / "labels").symlink_to(labels.resolve(), target_is_directory=True)
    (staging / "classes.txt").write_text("\n".join(names) + "\n")
    return load_dataset("yolo", staging)


def _pair(sets: dict[str, Any], val_fraction: float, kind: str) -> tuple[Any, Any]:
    print(f"format: {kind}; splits: {', '.join(sets)}")
    if "val" not in sets:
        print(f"no validation split: {val_fraction:.0%} of the images are held out")
        return random_split(sets["train"], val_fraction)
    return sets["train"], sets["val"]


def load_folder(root: str | Path, staging: str | Path,
                val_fraction: float = 0.2) -> tuple[Any, Any]:
    """(train, val) of a COCO, YOLO or Pascal VOC folder (Kaggle and Roboflow layouts)."""
    from lofop.data import load_dataset

    root, staging = Path(root), Path(staging)
    if not root.is_dir():
        raise FileNotFoundError(f"{root} is not a folder")
    dirs = _split_dirs(root)
    names = _yolo_names(root)
    if "train" in dirs:                       # COCO: a json per split folder
        jsons = {s: sorted(d.glob("*.json")) for s, d in dirs.items()}
        if all(jsons.values()):
            return _pair({s: load_dataset("coco", j[0], image_root=dirs[s])
                          for s, j in jsons.items()}, val_fraction, "COCO")
    if names and "train" in dirs and (dirs["train"] / "images").is_dir():   # train/images
        sets = {s: _yolo_split(d / "images", d / "labels", names, staging / s)
                for s, d in dirs.items() if (d / "images").is_dir() and (d / "labels").is_dir()}
        return _pair(sets, val_fraction, "YOLO")
    for images in sorted((p for p in root.rglob("images") if p.is_dir()), key=_depth):
        labels = images.parent / "labels"                           # images/train
        if names and labels.is_dir():
            sets = {}
            for split, aliases in SPLITS:
                alias = next((a for a in aliases
                              if (images / a).is_dir() and (labels / a).is_dir()), None)
                if alias:
                    sets[split] = _yolo_split(images / alias, labels / alias, names,
                                              staging / split)
            if not sets and any(p.suffix.lower() in IMAGE_TYPES for p in images.iterdir()):
                sets["train"] = _yolo_split(images, labels, names, staging / "train")
            if sets:
                return _pair(sets, val_fraction, "YOLO")
    for voc in sorted(root.rglob("Annotations"), key=_depth):
        if (voc.parent / "JPEGImages").is_dir():
            return _pair({"train": load_dataset("voc", voc.parent)}, val_fraction,
                         "Pascal VOC")
    for path in sorted(root.rglob("*.json"), key=_depth):              # one COCO file
        try:
            data = json.loads(path.read_text())
        except Exception:  # noqa: BLE001 - not json we can use
            continue
        if isinstance(data, dict) and {"images", "annotations", "categories"} <= data.keys():
            folders = sorted({p.parent for p in root.rglob("*")
                              if p.suffix.lower() in IMAGE_TYPES}, key=_depth)
            return _pair({"train": load_dataset("coco", path, image_root=folders[0]
                                                if folders else root)},
                         val_fraction, "COCO (one file)")
    raise FileNotFoundError(
        f"No dataset found under {root}. Supported: COCO (a json per split, or one json), "
        "YOLO with data.yaml or classes.txt (train/images + train/labels, or images/train + "
        "labels/train), Pascal VOC (Annotations/ + JPEGImages/).")


def kaggle_download(handle: str, upload_json: bool = False) -> Path:
    """Download a Kaggle dataset (``owner/name`` or its URL); return its folder.

    Credentials come from the Colab secrets ``KAGGLE_USERNAME`` + ``KAGGLE_KEY``
    (or ``KAGGLE_API_TOKEN``), or from an uploaded ``kaggle.json``; public
    datasets may also download without them.
    """
    import os

    handle = handle.strip().split("kaggle.com/datasets/")[-1].strip("/")
    if handle.count("/") != 1:
        raise ValueError("KAGGLE_DATASET must look like owner/dataset-name "
                         "(from the URL kaggle.com/datasets/owner/dataset-name)")
    if in_colab():
        from google.colab import userdata

        for key in ("KAGGLE_API_TOKEN", "KAGGLE_USERNAME", "KAGGLE_KEY"):
            try:
                value = userdata.get(key)
            except Exception:  # noqa: BLE001 - secret missing or not shared with the notebook
                value = None
            if value:
                os.environ[key] = value
        target = Path.home() / ".kaggle" / "kaggle.json"
        if upload_json and not target.is_file():
            print("Choose kaggle.json (kaggle.com → Settings → API → Create New Token)")
            data = next(iter(upload_files().values()))
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            target.chmod(0o600)
    import kagglehub

    return Path(kagglehub.dataset_download(handle))


def load_source(source: str, work: str | Path, *, kaggle: str = "", kaggle_json: bool = False,
                folder: str = "", val_fraction: float = 0.2, tag: str = "data") -> tuple[Any, Any]:
    """(train, val) of a choice of :data:`SOURCES`, with every class of the dataset."""
    from lofop.data import resolve_dataset

    work = Path(work)
    staging = work / "staging" / tag
    if source == "coco128":
        # COCO128's own val split is its train split; hold out a fifth to measure honestly.
        return random_split(resolve_dataset("coco128").load("train"), val_fraction)
    if source.startswith("COCO val2017"):
        coco = resolve_dataset("coco", splits=("val",), download=True).load("val")
        return random_split(coco, val_fraction)
    if source.startswith("Kaggle"):
        return load_folder(kaggle_download(kaggle, kaggle_json), staging, val_fraction)
    if source.startswith("upload"):
        target = work / "uploads" / tag
        shutil.rmtree(target, ignore_errors=True)
        target.mkdir(parents=True)
        for name, data in upload_files().items():
            with zipfile.ZipFile(io.BytesIO(data)) as archive:
                archive.extractall(target)
            print("unpacked", name)
        return load_folder(target, staging, val_fraction)
    if str(folder).startswith("/content/drive"):
        mount_drive()
    return load_folder(folder, staging, val_fraction)


def class_plan(class_names: Sequence[str], per_stage: int = 10) -> list[list[str]]:
    """The classes of every stage: stage 1 has ``per_stage``, each next one ``per_stage`` more."""
    if per_stage < 1:
        raise ValueError("per_stage must be at least 1")
    names = list(class_names)
    return [names[:end] for end in range(per_stage, len(names) + per_stage, per_stage)]


def next_stage_classes(known: Sequence[str], available: Sequence[str],
                       per_stage: int = 10) -> list[str]:
    """The classes of the next fine-tune: what the model knows, plus ``per_stage`` more.

    Known classes that the dataset also has come first, in their order (their
    head rows are kept); then the dataset's other classes, in its order, until
    there are ``per_stage`` more. A dataset that shares no class with the
    model starts a new list of ``len(known) + per_stage`` classes.
    """
    have = set(available)
    kept = [name for name in known if name in have]
    fresh = [name for name in available if name not in set(kept)]
    return kept + fresh[:max(0, len(known) + per_stage - len(kept))]


def stage_of(path: str | Path, class_count: int, per_stage: int = 10) -> int:
    """The stage a saved model finished: ``stage3_...`` → 3; else from its class count."""
    found = re.match(r"stage(\d+)_", Path(path).name)
    return int(found.group(1)) if found else max(1, -(-class_count // per_stage))


def stage_split(dataset: Any, class_names: Sequence[str], name: str = "stage") -> Any:
    """``dataset`` with only ``class_names``, renumbered 0..n-1 in that order.

    Images without any of these classes are left out; other objects in the
    kept images are not labelled (they are learnt in a later stage).
    """
    from lofop.data import BoxAnnotation, Category, Dataset, Sample

    by_id = {c.id: c.name for c in dataset.categories}
    index = {n: i for i, n in enumerate(class_names)}
    missing = [n for n in class_names if n not in set(by_id.values())]
    if missing:
        raise ValueError(f"not classes of this dataset: {missing}")
    subset = Dataset(name, [Category(id=i, name=n) for i, n in enumerate(class_names)],
                     image_root=dataset.image_root)
    for sample in dataset.samples:
        boxes = [BoxAnnotation(bbox=a.bbox, category_id=index[by_id[a.category_id]],
                               attributes=dict(a.attributes), segmentation=a.segmentation,
                               keypoints=a.keypoints)
                 for a in sample.annotations if by_id.get(a.category_id) in index]
        if boxes:
            subset.add_sample(Sample(image=sample.image, width=sample.width,
                                     height=sample.height, annotations=boxes, id=sample.id))
    return subset


def describe(train: Any, val: Any, preview_dir: str | Path | None = None, limit: int = 2) -> None:
    """Print the split sizes and classes; show a few annotated images."""
    from lofop.data import visualize_dataset

    names = class_names_of(train)
    print(f"train {len(train.samples)} images, val {len(val.samples)} images, "
          f"{len(names)} classes: {', '.join(names)}")
    if preview_dir is not None and limit:
        for path in visualize_dataset(train, preview_dir, limit=limit):
            _show_image(path)


# ----------------------------------------------------------------------------- training


class EpochPrinter:
    """Print one line per epoch and keep the rows for :func:`plot_training`.

    Native models report every loss term per batch (``box``, ``cls``, ...,
    ``distill`` with a teacher); the line shows their epoch means. RT-DETR and
    D-FINE report their total loss. RF-DETR trains with rfdetr's own trainer,
    which prints its own progress; its rows are read from ``metrics.csv``
    afterwards (:func:`rfdetr_rows`).
    """

    METRICS = ("map50_95", "map50", "precision", "recall")

    def __init__(self, epochs: int, out: Callable[[str], Any] = print) -> None:
        self.epochs = int(epochs)
        self.rows: list[dict[str, float]] = []
        self._sums: dict[str, float] = {}
        self._batches = 0
        self._lr: float | None = None
        self._start = time.perf_counter()
        self._out = out

    def attach(self, model: Any) -> EpochPrinter:
        model.add_callback("train.batch_end", self.on_batch)
        model.add_callback("train.epoch_end", self.on_epoch)
        return self

    def on_batch(self, event: Any) -> None:
        payload = event.payload
        losses = payload.get("losses")
        if losses is None and payload.get("loss") is not None:
            losses = {"total": payload["loss"]}
        for key, value in (losses or {}).items():
            self._sums[key] = self._sums.get(key, 0.0) + float(value)
        self._batches += 1
        if payload.get("lr") is not None:
            self._lr = float(payload["lr"])

    def on_epoch(self, event: Any) -> None:
        payload = event.payload
        row: dict[str, float] = {"epoch": int(payload["epoch"]) + 1}
        if self._batches:
            row.update({key: value / self._batches for key, value in self._sums.items()})
        if "total" not in row and payload.get("loss") is not None:
            row["total"] = float(payload["loss"])
        metrics = payload.get("metrics") or {}
        row.update({key: float(metrics[key]) for key in self.METRICS
                    if metrics.get(key) is not None})
        if self._lr is not None:
            row["lr"] = self._lr
        row["seconds"] = time.perf_counter() - self._start
        self.rows.append(row)
        self._out(self.format(row))
        self._sums, self._batches, self._start = {}, 0, time.perf_counter()

    def format(self, row: dict[str, float]) -> str:
        losses = [k for k in row if k not in ("epoch", "lr", "seconds", *self.METRICS)]
        losses.sort(key=lambda k: (k != "total", k))
        parts = [f"epoch {int(row['epoch']):>3}/{self.epochs}"]
        parts.append("loss " + " ".join(f"{k} {row[k]:.4f}" for k in losses))
        if any(k in row for k in self.METRICS):
            parts.append("val " + " ".join(f"{k} {row[k]:.4f}" for k in self.METRICS if k in row))
        if "lr" in row:
            parts.append(f"lr {row['lr']:.2e}")
        parts.append(f"{row['seconds']:.0f}s")
        return " | ".join(parts)


def rfdetr_rows(run_dir: str | Path) -> list[dict[str, float]]:
    """Per-epoch rows from rfdetr's ``metrics.csv`` (or the older ``log.txt``)."""
    run_dir = Path(run_dir)
    metrics = run_dir / "metrics.csv"
    if metrics.is_file():
        import pandas as pd

        names = {"train/loss": "total", "train/loss_ce": "ce", "train/loss_bbox": "bbox",
                 "train/loss_giou": "giou", "val/mAP_50_95": "map50_95", "val/mAP_50": "map50",
                 "val/precision": "precision", "val/recall": "recall"}
        table = pd.read_csv(metrics)
        columns = [c for c in names if c in table.columns]
        merged = table.groupby("epoch")[columns].last()
        return [{"epoch": int(epoch) + 1,
                 **{names[c]: float(row[c]) for c in columns if pd.notna(row[c])}}
                for epoch, row in merged.iterrows()]
    rows: list[dict[str, float]] = []
    log = run_dir / "log.txt"
    for line in log.read_text().splitlines() if log.is_file() else []:
        try:
            record = json.loads(line)
        except ValueError:
            continue
        row = {"epoch": int(record.get("epoch", len(rows))) + 1,
               "total": float(record.get("train_loss", float("nan")))}
        scores = record.get("test_coco_eval_bbox")
        if isinstance(scores, list) and len(scores) > 1:
            row["map50_95"], row["map50"] = float(scores[0]), float(scores[1])
        rows.append(row)
    return rows


def attach_teacher(model: Any, teacher: str, device: str,
                   conf: float = 0.5) -> tuple[Any, dict[str, Any]]:
    """(guide, train keywords) for distillation from ``teacher``, or (None, {})."""
    if not teacher or teacher == "none":
        return None, {}
    if is_adapter(model):
        print("Distillation teaches LOFOP-native students; this adapter trains without it.")
        return None, {}
    if getattr(model, "task", "detect") != "detect":
        print("Distillation teaches detection students; this model trains without it.")
        return None, {}
    from lmg.distill import DistillError, TeacherGuide

    try:
        guide = TeacherGuide(teacher, list(model.class_names), device=device, conf=conf)
    except DistillError as error:
        print("Teacher not used:", error)
        return None, {}
    guide.attach(model.model)
    print(f"teacher {teacher} teaches {guide.shared_classes} of the "
          f"{len(model.class_names)} classes (the ones it knows by name)")
    return guide, {"target_hook": guide.target_hook, "loss_hook": guide.loss_hook}


def best_weights(model: Any, run_dir: str | Path) -> Path:
    """The best weights a run saved: best.pt, an adapter's best/ folder or .pth file."""
    run_dir = Path(run_dir)
    if not is_adapter(model):
        names: tuple[str, ...] = ("best.pt", "last.pt")
    elif model.spec.family == "rfdetr":
        names = ("checkpoint_best_total.pth", "checkpoint_best_ema.pth",
                 "checkpoint_best_regular.pth", "checkpoint.pth")
    else:
        names = ("best", "last")
    for name in names:
        if (run_dir / name).exists():
            return run_dir / name
    raise FileNotFoundError(f"no weights were saved in {run_dir}")


def train(model: Any, train_set: Any, val_set: Any, *, run_dir: str | Path, epochs: int,
          image_size: int, batch_size: int, lr: float, device: str, teacher: str = "none",
          teacher_conf: float = 0.5, warmup_epochs: int | None = None,
          workers: int = 2) -> tuple[list[dict[str, float]], Path]:
    """Train with a line per epoch; return (rows for the graphs, best weights)."""
    run_dir = Path(run_dir)
    printer = EpochPrinter(epochs).attach(model)
    guide, hooks = attach_teacher(model, teacher, device, teacher_conf)
    cuda = str(device).startswith("cuda")
    started = time.perf_counter()
    try:
        if is_adapter(model):
            model.train(train_data=train_set, val_data=val_set, epochs=epochs,
                        batch=min(batch_size, 8), lr=lr, output_dir=run_dir, device=device,
                        workers=workers, amp=cuda)
        else:
            options: dict[str, Any] = dict(
                train_data=train_set, val_data=val_set, epochs=epochs, image_size=image_size,
                batch_size=batch_size, lr=lr, amp=cuda, workers=workers,
                checkpoint_dir=run_dir, **hooks)
            if warmup_epochs is not None:
                options["warmup_epochs"] = warmup_epochs
            model.train(**options)
    finally:
        if guide is not None:
            guide.detach()
            print(f"the teacher added {guide.pseudo_labels} box(es) the labels missed")
    rows = printer.rows
    if is_adapter(model) and model.spec.family == "rfdetr":
        rows = rfdetr_rows(run_dir)
    print(f"finished in {(time.perf_counter() - started) / 60:.1f} min")
    return rows, best_weights(model, run_dir)


def default_lr(model: Any, finetune: bool) -> float:
    if is_adapter(model):
        return 1e-4
    return 1e-3 if finetune else 1e-2


def evaluate(model: Any, dataset: Any, batch_size: int = 8) -> dict[str, float]:
    metrics = model.evaluate(data=dataset, batch_size=batch_size)
    return {key: round(float(getattr(metrics, key)), 4)
            for key in ("map50_95", "map50", "precision", "recall")}


# ----------------------------------------------------------------------------- .pt files


def save_pt(name: str, weights: str | Path, target: str | Path,
            class_names: Sequence[str], **info: Any) -> Path:
    """Write a stage's model as one ``.pt`` file.

    A native model's checkpoint is copied as it is (``LOFOP("file.pt")`` opens
    it anywhere). An adapter saves its weights in its own format (a ``best/``
    folder for RT-DETR and D-FINE, a ``.pth`` for RF-DETR); those files are
    stored inside the ``.pt`` with the model's name and classes, and
    :func:`load_pt` unpacks them.
    """
    import torch

    weights, target = Path(weights), Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    if weights.suffix == ".pt":
        shutil.copy2(weights, target)
        return target
    files = ({str(p.relative_to(weights.parent)): p.read_bytes()
              for p in sorted(weights.rglob("*")) if p.is_file()}
             if weights.is_dir() else {weights.name: weights.read_bytes()})
    torch.save({"format": ADAPTER_PT, "model": name, "weights": weights.name,
                "class_names": list(class_names), "files": files,
                "info": {k: v for k, v in info.items() if isinstance(v, (str, int, float))}},
               target)
    return target


def load_pt(path: str | Path, work: str | Path, device: str) -> tuple[Any, str]:
    """(model, name) from a ``.pt`` of :func:`save_pt`, a LOFOP checkpoint or an export.

    An exported file (``.onnx``, ``.xml``, ``.tflite``,
    ``.torchscript``) loads for prediction only: it holds the fused deployment
    graph, not trainable weights.
    """
    import torch
    from lofop import LOFOP

    path = Path(path)
    if path.suffix != ".pt":
        model = LOFOP(path)
        print(f"{path.name}: exported model, for prediction only (fine-tune its .pt)")
        return model, getattr(model, "name", path.stem)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(payload, dict) and payload.get("format") == ADAPTER_PT:
        folder = Path(work) / "unpacked" / path.stem
        shutil.rmtree(folder, ignore_errors=True)
        for relative, data in payload["files"].items():
            file = (folder / relative).resolve()
            if folder.resolve() not in file.parents:
                raise ValueError(f"{path.name} holds an unsafe file name: {relative}")
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(data)
        model = LOFOP(payload["model"], weights=str(folder / payload["weights"]), device=device)
        model.class_names = list(payload["class_names"])
        return model, payload["model"]
    model = LOFOP(path, device=device)
    return model, model.name


def can_train(model: Any) -> bool:
    """Whether ``model`` holds trainable weights (not an export, not fused)."""
    from lofop.models.adapters import DetrModel

    if isinstance(model, DetrModel):
        return True
    inner = getattr(model, "model", None)
    if not hasattr(model, "model_config") or inner is None:
        return False                          # an exported file on a runtime
    from lofop.models.blocks import has_folded

    return not has_folded(inner)


# ----------------------------------------------------------------------------- more classes


def _with_classes(config: Any, count: int) -> Any:
    config = copy.deepcopy(config)

    def visit(node: Any) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                if key == "num_classes":
                    node[key] = count
                else:
                    visit(value)
        elif isinstance(node, list):
            for value in node:
                visit(value)

    visit(config)
    return config


def _transfer(source: Any, target: Any, old: list[str], new: list[str], probe: Any) -> tuple:
    """Copy the weights that fit, and the class rows of the classes both lists share."""
    wanted, probe_state = target.state_dict(), probe.state_dict()
    class_keys = {k for k, v in wanted.items() if probe_state[k].shape != v.shape}
    old_index = {name.lower(): i for i, name in enumerate(old)}
    pairs = [(j, old_index[n.lower()]) for j, n in enumerate(new) if n.lower() in old_index]
    merged, copied = {}, 0
    for key, value in source.state_dict().items():
        if key not in wanted:
            continue
        fresh = wanted[key]
        if key not in class_keys:
            if fresh.shape == value.shape:
                merged[key], copied = value, copied + 1
            continue
        extra = value.shape[0] - len(old)
        if value.shape[1:] != fresh.shape[1:] or extra != fresh.shape[0] - len(new):
            continue
        tensor = fresh.clone()
        for j, i in pairs:
            tensor[j] = value[i]
        if extra > 0:
            tensor[-extra:] = value[-extra:]
        merged[key] = tensor
    target.load_state_dict(merged, strict=False)
    return copied, len(wanted) - len(class_keys), len(pairs)


def add_classes(model: Any, class_names: Sequence[str], image_size: int, device: str) -> Any:
    """``model`` ready to learn ``class_names``; the classes it knew keep their weights.

    Adapters are returned as they are: their ``train()`` rebuilds the class
    head and keeps the rows of the classes both share.
    """
    from lofop import LOFOP

    if is_adapter(model):
        print(f"{model.name}: the class head is rebuilt for {len(class_names)} classes "
              "when training starts")
        return model
    old, new = list(model.class_names), list(class_names)
    if old == new:
        print("same classes: the whole model continues training")
        return model
    fresh = LOFOP(_with_classes(model.model_config, len(new)), class_names=new,
                  image_size=int(image_size), device=device)
    probe = LOFOP(_with_classes(model.model_config, len(new) + 1), device="cpu")
    fresh.name = model.name
    copied, total, shared = _transfer(model.model, fresh.model, old, new, probe.model)
    print(f"{model.name}: {len(old)} → {len(new)} classes; {copied}/{total} weights kept, "
          f"{shared} known class(es) keep their head rows")
    return fresh


# ----------------------------------------------------------------------------- graphs


def plot_training(rows: Sequence[dict[str, float]], title: str = "") -> None:
    """One graph per loss term, one for the validation metrics, one for the learning rate."""
    import matplotlib.pyplot as plt

    if not rows:
        print("no epochs were recorded")
        return
    skip = ("epoch", "seconds", "lr", *EpochPrinter.METRICS)
    losses = sorted({k for r in rows for k in r if k not in skip}, key=lambda k: (k != "total", k))
    panels = [(k, [k]) for k in losses]
    if any(m in r for r in rows for m in EpochPrinter.METRICS):
        panels.append(("validation", list(EpochPrinter.METRICS)))
    if any("lr" in r for r in rows):
        panels.append(("learning rate", ["lr"]))
    columns = 3
    lines = (len(panels) + columns - 1) // columns
    fig, axes = plt.subplots(lines, columns, figsize=(5 * columns, 3.2 * lines), squeeze=False)
    epochs = [r["epoch"] for r in rows]
    for ax, (name, keys) in zip(axes.flat, panels, strict=False):
        for key in keys:
            values = [r.get(key) for r in rows]
            if any(v is not None for v in values):
                ax.plot(epochs, values, marker="o", label=key)
        ax.set(title=f"{name} loss" if name in losses else name, xlabel="epoch")
        if len(keys) > 1:
            ax.legend(fontsize=8)
    for ax in list(axes.flat)[len(panels):]:
        ax.axis("off")
    if title:
        fig.suptitle(title)
    plt.tight_layout()
    plt.show()


def plot_detections(results: Sequence[Any], title: str = "") -> None:
    """Detections per class and the confidence histogram of some results."""
    import matplotlib.pyplot as plt

    counts: dict[str, int] = {}
    scores: list[float] = []
    for result in results:
        for label, score in zip(result.labels, result.scores, strict=True):
            name = result.class_name(int(label))
            counts[name] = counts.get(name, 0) + 1
            scores.append(float(score))
    if not scores:
        print("no detections: try a lower CONF")
        return
    top = sorted(counts.items(), key=lambda kv: kv[1])[-15:]
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.5))
    axes[0].barh([k for k, _ in top], [v for _, v in top])
    axes[0].set(title=f"{title} detections per class", xlabel="count")
    axes[1].hist(scores, bins=20, range=(0, 1))
    axes[1].set(title=f"{title} confidence", xlabel="score")
    plt.tight_layout()
    plt.show()


# ----------------------------------------------------------------------------- prediction


def mount_drive() -> None:
    if in_colab() and not Path("/content/drive/MyDrive").is_dir():
        from google.colab import drive

        drive.mount("/content/drive")


def upload_files() -> dict[str, bytes]:
    """Files chosen on your computer (Colab's upload button)."""
    if not in_colab():
        raise RuntimeError("Uploading from your computer needs Google Colab; "
                           "give a path instead")
    from google.colab import files

    return files.upload()


def save_uploads(folder: str | Path) -> list[Path]:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    saved = []
    for name, data in upload_files().items():
        (folder / Path(name).name).write_bytes(data)
        saved.append(folder / Path(name).name)
    return saved


def predict_photos(model: Any, photos: Iterable[str | Path], conf: float,
                   out_dir: str | Path, width: int = 520) -> list[Any]:
    """Predict on photos and show each annotated photo."""
    results = model.predict([str(p) for p in photos], conf=conf, save=True, save_dir=out_dir)
    for result in results:
        print(f"{Path(str(result.source)).name}: {len(result)} detection(s) "
              + ", ".join(sorted({result.class_name(int(k)) for k in result.labels})))
        _show_image(result.save_path, width)
    return results


def predict_video(model: Any, source: str | Path, target: str | Path, conf: float = 0.25,
                  every: int = 1, max_frames: int = 600) -> list[dict[str, Any]]:
    """Detect on a video file; write an annotated MP4; return per-frame stats."""
    import cv2
    import numpy as np
    from PIL import Image

    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise ValueError(f"cannot open the video {source}")
    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    Path(target).parent.mkdir(parents=True, exist_ok=True)
    writer, stats, index = None, [], -1
    while len(stats) < max_frames:
        ok, frame = capture.read()
        if not ok:
            break
        index += 1
        if index % every:
            continue
        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        start = time.perf_counter()
        result = model.predict(image, conf=conf)[0]
        elapsed = (time.perf_counter() - start) * 1000
        drawn = cv2.cvtColor(np.asarray(result.plot(image).convert("RGB")), cv2.COLOR_RGB2BGR)
        if writer is None:
            writer = cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*"mp4v"),
                                     max(1.0, fps / every), (drawn.shape[1], drawn.shape[0]))
        writer.write(drawn)
        stats.append({"frame": index, "detections": len(result), "ms": elapsed})
    capture.release()
    if writer is not None:
        writer.release()
    print(f"{len(stats)} frames → {target}")
    return stats


def show_video(path: str | Path, width: int = 640, limit_mb: float = 50) -> Path:
    """Play an MP4 in the notebook (re-encoded to H.264, which browsers play)."""
    path = Path(path)
    web = path.with_name(path.stem + "_h264.mp4")
    if shutil.which("ffmpeg"):
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(path), "-vf",
                        "scale=trunc(iw/2)*2:trunc(ih/2)*2", "-vcodec", "libx264",
                        "-pix_fmt", "yuv420p", str(web)], check=False)
    shown = web if web.is_file() else path
    if shown.stat().st_size > limit_mb * 1e6:
        print(f"{shown.name} is too large to play here; download it")
        return shown
    from IPython.display import HTML

    data = base64.b64encode(shown.read_bytes()).decode()
    _display(HTML(f'<video width="{width}" controls><source type="video/mp4" '
                  f'src="data:video/mp4;base64,{data}"></video>'))
    return shown


def plot_video(stats: Sequence[dict[str, Any]], title: str = "") -> None:
    import matplotlib.pyplot as plt

    if not stats:
        return
    frames = [s["frame"] for s in stats]
    times = [s["ms"] for s in stats[1:]] or [stats[0]["ms"]]
    mean = sum(times) / len(times)
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.2))
    axes[0].plot(frames, [s["detections"] for s in stats])
    axes[0].set(title=f"{title} detections per frame", xlabel="frame")
    axes[1].plot(frames, [s["ms"] for s in stats])
    axes[1].set(title=f"{title} {mean:.0f} ms per frame (~{1000 / mean:.1f} FPS)",
                xlabel="frame", ylabel="ms")
    plt.tight_layout()
    plt.show()


def sample_video(datasets: Sequence[Any], target: str | Path, frames: int = 48,
                 fps: int = 4, size: tuple[int, int] = (640, 480)) -> Path:
    """A short MP4 made of dataset images (one per frame), for trying video inference."""
    import cv2
    import numpy as np

    width, height = size
    writer = cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for path in [d.image_path(s) for d in datasets for s in d.samples][:frames]:
        image = cv2.imread(str(path))
        scale = min(width / image.shape[1], height / image.shape[0])
        image = cv2.resize(image, (int(image.shape[1] * scale), int(image.shape[0] * scale)))
        canvas = np.full((height, width, 3), 114, np.uint8)
        top, left = (height - image.shape[0]) // 2, (width - image.shape[1]) // 2
        canvas[top:top + image.shape[0], left:left + image.shape[1]] = image
        writer.write(canvas)
    writer.release()
    return Path(target)


_PHOTO_JS = """
async function lmgTakePhoto(quality) {
  const div = document.createElement('div');
  const button = document.createElement('button');
  button.textContent = 'Take photo';
  div.appendChild(button);
  const video = document.createElement('video');
  video.style.display = 'block';
  const stream = await navigator.mediaDevices.getUserMedia({video: true});
  document.body.appendChild(div);
  div.appendChild(video);
  video.srcObject = stream;
  await video.play();
  google.colab.output.setIframeHeight(document.documentElement.scrollHeight, true);
  await new Promise((resolve) => button.onclick = resolve);
  const canvas = document.createElement('canvas');
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  canvas.getContext('2d').drawImage(video, 0, 0);
  stream.getVideoTracks()[0].stop();
  div.remove();
  return canvas.toDataURL('image/jpeg', quality);
}
"""

_LIVE_JS = """
var lmgVideo = null, lmgDiv = null, lmgStream = null, lmgCanvas = null, lmgShown = null;
var lmgLabel = null, lmgPending = null, lmgStop = false;
function lmgRemove() {
  if (lmgStream) { lmgStream.getVideoTracks()[0].stop(); }
  if (lmgDiv) { lmgDiv.remove(); }
  lmgVideo = lmgDiv = lmgStream = lmgCanvas = lmgShown = lmgLabel = null;
}
function lmgFrame() {
  if (!lmgStop) { window.requestAnimationFrame(lmgFrame); }
  if (lmgPending) {
    var data = '';
    if (!lmgStop) {
      lmgCanvas.getContext('2d').drawImage(lmgVideo, 0, 0, 640, 480);
      data = lmgCanvas.toDataURL('image/jpeg', 0.8);
    }
    var resolve = lmgPending; lmgPending = null; resolve(data);
  }
}
async function lmgCreate() {
  if (lmgDiv !== null) { return; }
  lmgDiv = document.createElement('div');
  lmgDiv.style.maxWidth = '660px';
  document.body.appendChild(lmgDiv);
  var stop = document.createElement('button');
  stop.textContent = 'Stop the camera';
  stop.onclick = () => { lmgStop = true; };
  lmgDiv.appendChild(stop);
  lmgLabel = document.createElement('span');
  lmgLabel.style.marginLeft = '12px';
  lmgDiv.appendChild(lmgLabel);
  lmgShown = document.createElement('img');
  lmgShown.style.display = 'block';
  lmgShown.style.width = '640px';
  lmgDiv.appendChild(lmgShown);
  lmgVideo = document.createElement('video');
  lmgVideo.setAttribute('playsinline', '');
  lmgVideo.width = 160;
  lmgDiv.appendChild(lmgVideo);
  lmgStream = await navigator.mediaDevices.getUserMedia({video: {width: 640, height: 480}});
  lmgVideo.srcObject = lmgStream;
  await lmgVideo.play();
  lmgCanvas = document.createElement('canvas');
  lmgCanvas.width = 640; lmgCanvas.height = 480;
  google.colab.output.setIframeHeight(document.documentElement.scrollHeight, true);
  window.requestAnimationFrame(lmgFrame);
}
async function lmgStep(label, shown) {
  if (lmgStop) { lmgRemove(); lmgStop = false; return ''; }
  await lmgCreate();
  if (label) { lmgLabel.textContent = label; }
  if (shown) { lmgShown.src = shown; }
  return await new Promise((resolve) => { lmgPending = resolve; });
}
"""


def _decode_data_url(data_url: str) -> Any:
    from PIL import Image

    data = base64.b64decode(data_url.split(",", 1)[1])
    return Image.open(io.BytesIO(data)).convert("RGB")


def _encode_jpeg(image: Any) -> str:
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


def webcam_photo(model: Any, conf: float, out_dir: str | Path) -> Any:
    """Take one photo with your webcam (Colab) and predict on it."""
    if not in_colab():
        raise RuntimeError("The webcam photo needs Google Colab; use live_webcam() locally")
    from google.colab.output import eval_js
    from IPython.display import Javascript

    _display(Javascript(_PHOTO_JS))
    image = _decode_data_url(eval_js("lmgTakePhoto(0.9)"))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"webcam_{time.strftime('%H%M%S')}.jpg"
    image.save(path)
    return predict_photos(model, [path], conf, out_dir / "predicted")[0]


def live_webcam(model: Any, conf: float = 0.25, seconds: float = 60) -> list[dict[str, Any]]:
    """Live detection on your webcam until you press *Stop the camera* (or ``seconds``).

    In Colab the browser sends each camera frame to the notebook and shows the
    annotated frame it gets back. On a local Jupyter it opens an OpenCV window
    (press ``q`` to stop).
    """
    stats: list[dict[str, Any]] = []
    if not in_colab():
        start = time.perf_counter()
        for index, result in enumerate(model.predict(0, stream=True, show=True, conf=conf)):
            stats.append({"frame": index, "detections": len(result), "ms": 0.0})
            if time.perf_counter() - start > seconds:
                break
        return stats
    from google.colab.output import eval_js
    from IPython.display import Javascript

    _display(Javascript(_LIVE_JS))
    label, shown, start = "", "", time.perf_counter()
    while time.perf_counter() - start < seconds:
        data = eval_js(f"lmgStep({json.dumps(label)}, {json.dumps(shown)})")
        if not data:
            break
        image = _decode_data_url(data)
        began = time.perf_counter()
        result = model.predict(image, conf=conf)[0]
        elapsed = (time.perf_counter() - began) * 1000
        stats.append({"frame": len(stats), "detections": len(result), "ms": elapsed})
        names = sorted({result.class_name(int(k)) for k in result.labels})
        label = f"{len(result)} detection(s) {', '.join(names)} · {elapsed:.0f} ms"
        shown = _encode_jpeg(result.plot(image))
    eval_js("lmgStop = true")            # time is up: release the camera
    eval_js("lmgStep('', '')")
    print(f"{len(stats)} frames")
    return stats


# ----------------------------------------------------------------------------- export


FORMAT_SUFFIX = {"onnx": ".onnx", "openvino": ".xml", "torchscript": ".torchscript",
                 "litert": ".tflite"}
FORMAT_TOOLS = {"openvino": ("openvino", "lofop[openvino]"),
                "litert": ("ai_edge_litert", "lofop[litert]")}


def _ensure_tools(fmt: str) -> None:
    from lmg.catalog import REFUSED_FORMATS

    if fmt in REFUSED_FORMATS:
        raise ValueError(REFUSED_FORMATS[fmt])
    module, extra = FORMAT_TOOLS.get(fmt, (None, None))
    if module is None:
        return
    try:
        __import__(module)
    except ImportError:
        print(f"installing {extra} ...")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", f"{extra}>=1.3.2"],
                       check=True)


def _size_mb(path: Path) -> float:
    files = [path] if path.is_file() else [p for p in path.rglob("*") if p.is_file()]
    if path.suffix == ".xml" and path.with_suffix(".bin").is_file():
        files.append(path.with_suffix(".bin"))
    return round(sum(p.stat().st_size for p in files) / 1e6, 1)


def export(model: Any, weights: str | Path, pt_file: str | Path, formats: Iterable[str],
           out_dir: str | Path, label: str, device: str, verify: bool = True) -> list[dict]:
    """Export to each format (``pt`` = the stage's .pt file); return one row per format.

    Each format gets its own folder (the OpenVINO exporter writes a temporary
    ``<name>.onnx`` next to its file). ``verify`` compares each file with
    PyTorch on random inputs; a barely trained model can miss that check by
    chance, so a failed check is tried again on new inputs (3 attempts).
    """
    from lofop import LOFOP

    out_dir = Path(out_dir)
    rows, deploy = [], None
    for fmt in [f.strip().lower() for f in formats if f.strip()]:
        try:
            if fmt in ("pt", ".pt"):
                target = out_dir / "pt" / f"{label}.pt"
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(pt_file, target)
                rows.append({"format": "pt", "file": str(target), "MB": _size_mb(target),
                             "status": "ok"})
                continue
            _ensure_tools(fmt)
            target = out_dir / fmt / f"{label}{FORMAT_SUFFIX.get(fmt, '.' + fmt)}"
            if not is_adapter(model) and deploy is None:
                deploy = LOFOP(weights, device=device).fuse()   # folds BatchNorm and RepConv
            exporter = model if is_adapter(model) else deploy
            for attempt in range(1, 4):
                try:
                    path = Path(exporter.export(target, format=fmt, verify=verify))
                    break
                except Exception as error:
                    if "diverge" not in str(error) or attempt == 3:
                        raise
                    print(f"{fmt}: the check missed on random input {attempt}; trying another")
            status = "ok" if attempt == 1 else f"ok (check passed on attempt {attempt})"
            rows.append({"format": fmt, "file": str(path), "MB": _size_mb(path), "status": status})
        except Exception as error:  # noqa: BLE001 - reported in the table
            rows.append({"format": fmt, "file": "", "MB": None,
                         "status": f"failed: {type(error).__name__}"})
            print(f"{fmt} failed: {type(error).__name__}: {error}")
    return rows


def check_onnx(model: Any, onnx_file: str | Path, photos: Sequence[str], conf: float = 0.25,
               repeats: int = 3) -> list[dict[str, Any]]:
    """Run PyTorch and the exported ONNX (torch-free runtime) on the same photos."""
    from lofop import LOFOP

    runtime = LOFOP(onnx_file)
    rows = []
    for engine, runner in (("PyTorch", model), ("ONNX Runtime", runtime)):
        runner.predict(photos[0], conf=conf)
        start = time.perf_counter()
        for _ in range(repeats):
            results = runner.predict(list(photos), conf=conf)
        rows.append({"engine": engine,
                     "ms per image": round((time.perf_counter() - start) * 1000
                                           / (repeats * len(photos)), 1),
                     "detections": sum(len(r) for r in results)})
    return rows


def download(paths: Iterable[str | Path], to_drive: bool = False,
             drive_dir: str | Path = "/content/drive/MyDrive/lofop") -> None:
    """Copy files to Google Drive, or download them to your computer."""
    for path in map(Path, paths):
        if not path.exists():
            continue
        if to_drive:
            mount_drive()
            target = Path(drive_dir) / path.name
            target.parent.mkdir(parents=True, exist_ok=True)
            if path.is_dir():
                shutil.copytree(path, target, dirs_exist_ok=True)
            else:
                shutil.copy2(path, target)
            if path.suffix == ".xml" and path.with_suffix(".bin").is_file():
                shutil.copy2(path.with_suffix(".bin"), target.with_suffix(".bin"))
            print("saved to", target)
        elif in_colab():
            from google.colab import files

            if path.suffix == ".xml":           # OpenVINO: the .xml needs its .bin
                bundle = path.with_suffix(".zip")
                with zipfile.ZipFile(bundle, "w") as archive:
                    archive.write(path, path.name)
                    if path.with_suffix(".bin").is_file():
                        archive.write(path.with_suffix(".bin"), path.with_suffix(".bin").name)
                path = bundle
            files.download(str(path))
        else:
            print("saved", path)
