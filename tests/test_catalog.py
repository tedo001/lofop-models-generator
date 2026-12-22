"""Students, teachers and the licence guardrail."""

import pytest

from lmg import catalog

BLOCKED = ("rfdetr-atto", "rfdetr-femto", "rfdetr-pico", "rfdetr-xl", "rfdetr-2xl")


def test_students_cover_both_families():
    names = {s.name for s in catalog.students()}
    for name in ("lofop-n", "lofop-s", "lofop-m", "lofop-ex", "lofop-seg", "lofop-pos",
                 "lofop-mb-n", "lofop-mb-s", "lf-detr-n", "lf-detr-s", "lf-detr-ex",
                 "lf-detr-seg"):
        assert name in names, name


def test_student_kinds():
    assert catalog.student("lofop-n").dense
    assert not catalog.student("lf-detr-n").dense
    assert catalog.student("lofop-seg").task == "segment"
    assert catalog.student("lofop-pos").task == "pose"
    with pytest.raises(KeyError):
        catalog.student("nope")


def test_teacher_menu_is_apache_only():
    teachers = catalog.teachers()
    assert teachers == list(catalog.TEACHER_CHOICES)
    assert not set(teachers) & set(BLOCKED)


@pytest.mark.parametrize("name", BLOCKED)
def test_non_apache_rfdetr_weights_are_refused(name):
    allowed, why = catalog.teacher_allowed(name)
    assert not allowed and why


def test_refused_teacher_cannot_be_loaded():
    from lmg.distill import DistillError, TeacherGuide

    with pytest.raises(DistillError):
        TeacherGuide("rfdetr-xl", ["person"], device="cpu")


def test_every_offered_export_format_is_open_source():
    names = {name for name, _, _ in catalog.EXPORT_FORMATS}
    assert names == {"onnx", "openvino", "litert", "torchscript"}
    assert not names & set(catalog.REFUSED_FORMATS)


def test_hub_datasets():
    names = {name for name, _, _ in catalog.hub_datasets()}
    assert {"coco", "coco128", "voc", "objects365"} <= names


def test_rtdetr_l_is_the_original_apache_weights():
    """rtdetr-l resolves to the RT-DETR authors' Apache-2.0 weights on Hugging Face."""
    card = catalog.teacher_card("rtdetr-l")
    assert card.license == "Apache-2.0"
    assert card.source == "PekingU/rtdetr_r50vd"
    assert card.url == "https://huggingface.co/PekingU/rtdetr_r50vd"


def test_every_offered_teacher_has_a_licence_and_a_source():
    for name in catalog.teachers():
        card = catalog.teacher_card(name)
        assert card.license == "Apache-2.0", name
        assert card.source and card.url.startswith("https://"), name


@pytest.mark.parametrize("name", ["deim-n", "deimv2-n", "deimv2-s", "lf-backv3-t",
                                  "lf-backv3-s"])
def test_deimv2_and_dinov3_models_are_never_teachers(name):
    """DEIMv2 is non-commercial and DINOv3 weights are under Meta's licence."""
    allowed, why = catalog.teacher_allowed(name)
    assert not allowed and why
    assert name not in catalog.teachers()


def test_students_are_lofop_native():
    from lofop import list_models

    families = list_models()
    native = set(families["lofop"]) | set(families["lf-detr"])
    students = {s.name for s in catalog.students()}
    assert students <= native
    assert not students & set(families.get("lf-backv3", []))


def test_the_run_records_the_teacher_licence_and_source(qtbot, tmp_path):
    from conftest import FAKE_CUDA, make_state
    from lmg.state import DatasetChoice
    from lmg.ui.pages.train import TrainPage

    state = make_state(FAKE_CUDA)
    page = TrainPage(state)
    qtbot.addWidget(page)
    state.set_dataset(DatasetChoice("shapes", {"format": "coco"}, ["a"], 4))
    page.use_teacher.setChecked(True)
    page.teacher.setCurrentIndex(page.teacher.findData("rtdetr-l"))
    assert "huggingface.co/PekingU/rtdetr_r50vd" in page.teacher_source.text()
    config = page.config()
    assert config.teacher == "rtdetr-l" and config.teacher_license == "Apache-2.0"
    assert config.teacher_source == "https://huggingface.co/PekingU/rtdetr_r50vd"
    config.run_dir = str(tmp_path / "run")
    import json

    saved = json.loads(config.save().read_text())
    assert saved["teacher_source"] == config.teacher_source
