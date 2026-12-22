"""lmg.colab: the helpers behind the simple Colab notebook (CPU only)."""

from types import SimpleNamespace

import matplotlib
import pytest
import torch

matplotlib.use("Agg")

from lmg import colab  # noqa: E402


def event(**payload):
    return SimpleNamespace(payload=payload)


@pytest.fixture(scope="module")
def shapes(tmp_path_factory):
    from lofop.data.synthetic import generate_shapes_dataset

    root = tmp_path_factory.mktemp("shapes")
    return generate_shapes_dataset(root / "images", num_images=12, image_size=64, seed=5)


def test_class_plan_adds_per_stage_classes():
    names = [f"c{i}" for i in range(25)]
    plan = colab.class_plan(names, per_stage=10)
    assert [len(stage) for stage in plan] == [10, 20, 25]
    assert plan[1][:10] == plan[0]                    # every stage keeps the earlier classes
    with pytest.raises(ValueError):
        colab.class_plan(names, per_stage=0)


def test_next_stage_classes_keeps_the_known_classes_first():
    coco = [f"c{i}" for i in range(80)]
    assert colab.next_stage_classes(coco[:10], coco) == coco[:20]
    assert colab.next_stage_classes(coco[:75], coco) == coco      # the last stage is shorter
    kaggle = ["helmet", "c3", "vest", "c1"]                          # shares c1 and c3
    assert colab.next_stage_classes(coco[:10], kaggle) == ["c1", "c3", "helmet", "vest"]
    other = [f"k{i}" for i in range(30)]                             # shares nothing
    assert colab.next_stage_classes(coco[:10], other) == other[:20]


def test_stage_split_keeps_only_the_stage_classes_renumbered(shapes):
    names = colab.class_names_of(shapes)
    chosen = [names[-1], names[0]]                    # order decides the new ids
    subset = colab.stage_split(shapes, chosen, "stage-1")
    assert colab.class_names_of(subset) == chosen
    ids = {a.category_id for s in subset.samples for a in s.annotations}
    assert ids <= {0, 1}
    kept = sum(1 for s in shapes.samples
               if any(colab.class_names_of(shapes)[a.category_id] in chosen
                      for a in s.annotations))
    assert len(subset.samples) == kept
    assert subset.image_path(subset.samples[0]).is_file()
    with pytest.raises(ValueError, match="not classes"):
        colab.stage_split(shapes, ["unicorn"])


def test_random_split_holds_out_a_fraction(shapes):
    train, val = colab.random_split(shapes, 0.25)
    assert len(train.samples) + len(val.samples) == len(shapes.samples)
    assert len(val.samples) == 3


def test_epoch_printer_prints_every_loss_term_and_metric():
    lines = []
    printer = colab.EpochPrinter(epochs=5, out=lines.append)
    for value in (1.0, 3.0):
        printer.on_batch(event(losses={"total": value, "box": value / 2}, lr=0.01))
    printer.on_epoch(event(epoch=0, loss=2.0, metrics={"map50_95": 0.25, "map50": 0.5}))
    row = printer.rows[0]
    assert row["epoch"] == 1 and row["total"] == 2.0 and row["box"] == 1.0
    assert row["map50_95"] == 0.25 and row["lr"] == 0.01
    assert lines[0].startswith("epoch   1/5 | loss total 2.0000 box 1.0000 | val map50_95 0.2500")
    printer.on_batch(event(loss=4.0))                 # adapters: the total loss only
    printer.on_epoch(event(epoch=1, loss=4.0, metrics=None))
    assert printer.rows[1]["total"] == 4.0 and "val" not in lines[1]


def test_plot_training_draws_one_panel_per_term():
    rows = [{"epoch": 1, "total": 2.0, "box": 1.0, "map50": 0.1, "lr": 0.01, "seconds": 1.0},
            {"epoch": 2, "total": 1.5, "box": 0.7, "map50": 0.2, "lr": 0.009, "seconds": 1.0}]
    colab.plot_training(rows, "test")
    import matplotlib.pyplot as plt

    axes = [ax for ax in plt.gcf().axes if ax.has_data()]
    assert {ax.get_title() for ax in axes} == {"total loss", "box loss", "validation",
                                               "learning rate"}
    plt.close("all")


def test_native_pt_round_trip_and_more_classes(tmp_path):
    from lofop import LOFOP

    first = [f"class{i}" for i in range(10)]
    model = LOFOP("lofop-n", class_names=first, image_size=128, device="cpu")
    checkpoint = model.save(tmp_path / "best.pt")
    saved = colab.save_pt("lofop-n", checkpoint, tmp_path / "models" / "stage1.pt", first)
    loaded, name = colab.load_pt(saved, tmp_path, "cpu")
    assert name == "lofop-n" and list(loaded.class_names) == first
    assert colab.can_train(loaded)

    more = first + [f"class{i}" for i in range(10, 20)]
    grown = colab.add_classes(loaded, more, 128, "cpu")
    assert list(grown.class_names) == more
    before, after = loaded.model.state_dict(), grown.model.state_dict()
    class_keys = [k for k in after if after[k].shape != before[k].shape]
    assert class_keys, "the class layers grow"
    for key in class_keys:
        if after[key].shape[0] == 20:                 # rows of the 10 known classes are kept
            assert torch.equal(after[key][:10], before[key][:10])
    unchanged = [k for k in after if k not in class_keys]
    assert all(torch.equal(after[k], before[k]) for k in unchanged)


def test_adapter_weights_travel_inside_one_pt(tmp_path, monkeypatch):
    best = tmp_path / "run" / "best"
    best.mkdir(parents=True)
    (best / "config.json").write_text('{"id2label": {"0": "dog"}}')
    (best / "model.safetensors").write_bytes(b"\x00weights")
    saved = colab.save_pt("rtdetr-r18", best, tmp_path / "stage1.pt", ["dog"], stage=1)
    payload = torch.load(saved, weights_only=True)
    assert payload["format"] == colab.ADAPTER_PT and payload["model"] == "rtdetr-r18"
    assert set(payload["files"]) == {"best/config.json", "best/model.safetensors"}

    opened = {}

    def fake_lofop(name, weights=None, device=None):
        opened.update(name=name, weights=weights)
        return SimpleNamespace(name=name, class_names=[])

    import lofop

    monkeypatch.setattr(lofop, "LOFOP", fake_lofop)
    model, name = colab.load_pt(saved, tmp_path / "work", "cpu")
    assert name == "rtdetr-r18" and model.class_names == ["dog"]
    unpacked = tmp_path / "work" / "unpacked" / "stage1" / "best"
    assert opened["weights"] == str(unpacked)
    assert (unpacked / "model.safetensors").read_bytes() == b"\x00weights"


def test_rfdetr_pth_is_packed_as_one_file(tmp_path):
    pth = tmp_path / "checkpoint_best_total.pth"
    pth.write_bytes(b"pth")
    saved = colab.save_pt("rfdetr-nano", pth, tmp_path / "out.pt", ["cat", "dog"])
    payload = torch.load(saved, weights_only=True)
    assert payload["files"] == {"checkpoint_best_total.pth": b"pth"}
    assert payload["weights"] == "checkpoint_best_total.pth"


def test_unsafe_names_in_a_pt_are_refused(tmp_path):
    torch.save({"format": colab.ADAPTER_PT, "model": "rtdetr-r18", "weights": "best",
                "class_names": ["x"], "files": {"../../evil.txt": b"x"}}, tmp_path / "bad.pt")
    with pytest.raises(ValueError, match="unsafe"):
        colab.load_pt(tmp_path / "bad.pt", tmp_path / "work", "cpu")


def test_load_folder_reads_a_roboflow_yolo_export(tmp_path):
    from PIL import Image

    root = tmp_path / "kaggle"
    for split, count in (("train", 3), ("valid", 1)):
        (root / split / "images").mkdir(parents=True)
        (root / split / "labels").mkdir(parents=True)
        for i in range(count):
            Image.new("RGB", (64, 48)).save(root / split / "images" / f"{split}{i}.jpg")
            (root / split / "labels" / f"{split}{i}.txt").write_text("1 0.5 0.5 0.25 0.5\n")
    (root / "data.yaml").write_text("names: ['cat', 'dog']\n")
    train, val = colab.load_folder(root, tmp_path / "staging")
    assert colab.class_names_of(train) == ["cat", "dog"]
    assert (len(train.samples), len(val.samples)) == (3, 1)
    box = train.samples[0].annotations[0]
    assert box.category_id == 1
    assert box.bbox == pytest.approx((24.0, 12.0, 40.0, 36.0))


def test_export_pt_row_copies_the_stage_file(tmp_path):
    stage = tmp_path / "stage1.pt"
    stage.write_bytes(b"pt")
    rows = colab.export(None, None, stage, ["pt"], tmp_path / "export", "stage1", "cpu")
    assert rows[0]["status"] == "ok"
    assert (tmp_path / "export" / "pt" / "stage1.pt").read_bytes() == b"pt"


@pytest.mark.parametrize("fmt", ["tensorrt", "Engine"])
def test_export_refuses_tensorrt_without_installing_it(fmt, tmp_path, monkeypatch, capsys):
    def never(*args, **kwargs):
        raise AssertionError("no package may be installed")

    monkeypatch.setattr(colab.subprocess, "run", never)
    [row] = colab.export(None, None, None, [fmt], tmp_path / "export", "stage1", "cpu")
    assert row["status"] == "failed: ValueError" and row["file"] == ""
    said = capsys.readouterr().out
    assert "proprietary licence" in said and "ONNX" in said


def test_stage_of():
    assert colab.stage_of("/x/stage3_30cls_lofop-n.pt", 30) == 3
    assert colab.stage_of("my_model.pt", 20, 10) == 2
    assert colab.stage_of("my_model.pt", 25, 10) == 3
    assert colab.stage_of("model.onnx", 0) == 1
