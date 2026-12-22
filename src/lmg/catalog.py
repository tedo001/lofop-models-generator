"""What the selectors offer: student variants, teachers, datasets, export formats.

Every list comes from LOFOP itself (:func:`lofop.list_models`,
:data:`lofop.data.DATASETS`, the exporter registry), so the application never
offers a name LOFOP would refuse. Teachers additionally pass LOFOP's licence
guardrail (:func:`lofop.zoo.adapter_spec`): the non-Apache ``rfdetr[plus]``
models (``atto``, ``femto``, ``pico``, ``xl``, ``2xl``) can never be selected,
and every teacher carries the source of its weights (:func:`teacher_card`).
Students are LOFOP-native only: the ``lofop`` and ``lf-detr`` families.
"""

from __future__ import annotations

from dataclasses import dataclass

#: The teachers this application offers for distillation, in menu order.
TEACHER_CHOICES = ("rtdetr-l", "rtdetr-x", "rfdetr-medium", "rfdetr-large")

#: Name prefixes refused whatever LOFOP says: LOFOP 1.3.2 and earlier listed DEIMv2 as
#: Apache-2.0, but the DEIMv2 License allows non-commercial use only, and LF-BACKV3 is
#: built on weights under Meta's DINOv3 License.
REFUSED_PREFIXES = {
    "deim": "is a DEIMv2 model; the DEIMv2 License allows non-commercial use only",
    "lf-backv3": "is built on DINOv3 weights, under Meta's DINOv3 License",
    "lfbackv3": "is built on DINOv3 weights, under Meta's DINOv3 License",
}

#: Export formats, as (registry name, label, file suffix).
EXPORT_FORMATS = (
    ("onnx", "ONNX", ".onnx"),
    ("openvino", "OpenVINO IR", ".xml"),
    ("litert", "LiteRT / TFLite", ".tflite"),
    ("torchscript", "TorchScript (deprecated)", ".torchscript"),
)

#: Export formats that are not offered, with the reason. LOFOP 1.3.2 still has them.
_TENSORRT_REASON = ("TensorRT is under NVIDIA's proprietary licence and is not offered; export "
                    "to ONNX, which runs on NVIDIA GPUs with ONNX Runtime")
REFUSED_FORMATS = {"tensorrt": _TENSORRT_REASON, "engine": _TENSORRT_REASON}

#: Why TorchScript is marked deprecated (shown on the Export page).
TORCHSCRIPT_NOTE = ("TorchScript is deprecated in PyTorch (torch.jit.trace and torch.jit.script "
                    "warn that they are deprecated); prefer ONNX, OpenVINO or LiteRT for "
                    "deployment. It stays available for existing TorchScript pipelines.")

#: Epoch presets on the training page.
EPOCH_PRESETS = (30, 100, 300)


@dataclass(frozen=True)
class Student:
    """A student variant: its name, family and task."""

    name: str
    family: str  # "lofop" or "lf-detr"
    task: str    # "detect", "segment" or "pose"

    @property
    def dense(self) -> bool:
        """Dense head (LOFOP-Detect family): soft-logit distillation applies."""
        return self.family == "lofop" and not self.name.startswith(("lofop-q", "lofop-mbq"))


def _task(name: str) -> str:
    if "seg" in name:
        return "segment"
    return "pose" if "pos" in name else "detect"


def students() -> list[Student]:
    """Trainable LOFOP and LF-DETR variants (current architectures only)."""
    from lofop import list_models

    models = list_models()
    return ([Student(n, "lofop", _task(n)) for n in models["lofop"]]
            + [Student(n, "lf-detr", _task(n)) for n in models["lf-detr"]])


def student(name: str) -> Student:
    """The :class:`Student` for ``name``."""
    for item in students():
        if item.name == name:
            return item
    raise KeyError(f"unknown student variant {name!r}")


def teacher_allowed(name: str) -> tuple[bool, str]:
    """Whether ``name`` may be a teacher, and why not.

    Asks LOFOP's own licence guardrail, then requires an Apache-2.0
    detection adapter.
    """
    from lofop.core.exceptions import ModelError
    from lofop.zoo import adapter_spec

    for prefix, reason in REFUSED_PREFIXES.items():
        if name.lower().startswith(prefix):
            return False, f"{name} {reason}"
    try:
        spec = adapter_spec(name)
    except ModelError as error:
        return False, str(error)
    if spec.license != "Apache-2.0":
        return False, f"{name} is licensed {spec.license}, not Apache-2.0"
    if spec.task != "detect":
        return False, f"{name} is a {spec.task} model; teachers must be detectors"
    return True, ""


#: Where adapter families whose ``source`` is a class name get their weights.
FAMILY_SOURCES = {"rfdetr": "https://github.com/roboflow/rf-detr"}

#: What the licence filter does and does not cover, in the words the UI shows.
LICENCE_SCOPE = ("The filter checks each teacher's declared weight licence. It does not "
                 "check the provenance of the data the weights were trained on, or the "
                 "legal status of weights distilled from them.")


@dataclass(frozen=True)
class TeacherCard:
    """A teacher's declared licence and the source of its weights."""

    name: str
    license: str
    source: str  # as LOFOP records it: a Hugging Face repo id or a package class
    url: str

    def describe(self) -> str:
        """One line for the teacher list: name, licence and where the weights come from."""
        return f"{self.name}: {self.license}, weights from {self.url}"


def teacher_card(name: str) -> TeacherCard:
    """The licence and weight source LOFOP's guardrail records for ``name``."""
    from lofop.zoo import adapter_spec

    spec = adapter_spec(name)
    if "/" in spec.source:
        url = f"https://huggingface.co/{spec.source}"
    else:
        url = f"{FAMILY_SOURCES.get(spec.family, spec.family)} ({spec.source})"
    return TeacherCard(name=name, license=spec.license, source=spec.source, url=url)


def teachers() -> list[str]:
    """The teacher menu: :data:`TEACHER_CHOICES` that pass the guardrail."""
    return [name for name in TEACHER_CHOICES if teacher_allowed(name)[0]]


def hub_datasets() -> list[tuple[str, str, float]]:
    """Built-in datasets as (name, title, download size in GB)."""
    from lofop.data import DATASETS

    return [(name, DATASETS[name].title, DATASETS[name].size_gb) for name in DATASETS.names()]
