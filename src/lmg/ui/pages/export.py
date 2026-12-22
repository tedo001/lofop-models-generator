"""Export & Publish: fuse, export to deployment formats, publish to the weights hub."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QHeaderView,
    QLineEdit,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
)

from lmg import catalog, tasks
from lmg.ui.components import Card, Page, TaskBar, button, field, hbox, label
from lmg.ui.pages.common import CheckpointPicker, LogView
from lmg.workers.process import ProcessJob

DEFAULT_REPO = "tedo001/LOFOPV1-WEIGHTS"


# Kept importable from here, as in 0.1.
export_model = tasks.export_model
publish = tasks.publish


class ExportPage(Page):
    def __init__(self, state) -> None:
        super().__init__("Export & Publish", "Deployment formats, and checked releases for "
                                             "the LOFOP weights hub.")
        self.state = state
        self.job: ProcessJob | None = None

        export = Card("Export")
        self.picker = CheckpointPicker(state)
        self.fuse = QCheckBox("Fuse for inference (fuse())")
        self.fuse.setChecked(True)
        self.format = QComboBox()
        for name, title, _ in catalog.EXPORT_FORMATS:
            self.format.addItem(title, name)
        self.format.currentIndexChanged.connect(self._format_changed)
        self.half = QCheckBox("FP16")
        self.dynamic = QCheckBox("Dynamic shapes")
        self.export_button = button("Export", "Primary", self.run_export)
        self.task_bar = TaskBar()
        self.task_bar.cancel_requested.connect(self.cancel)
        self.open_folder = button("Show in folder", "Link", self._open_folder)
        self.open_folder.setVisible(False)
        self.last_output: Path | None = None
        self.format_note = label("", "Note", wrap=True)
        export.body.addLayout(hbox(field("Checkpoint", self.picker), 1))
        export.body.addLayout(hbox(field("Format", self.format), self.fuse, self.half,
                                   self.dynamic, None, self.export_button))
        export.body.addWidget(self.format_note)
        export.body.addWidget(self.task_bar)
        export.body.addLayout(hbox(self.open_folder, None))
        self.body.addWidget(export)

        hub = Card("Publish to the weights hub", "fused .pt + .onnx, SHA-256 checked")
        self.variant = QLineEdit()
        self.variant.setPlaceholderText("variant (read from the checkpoint when empty)")
        self.image_size = QSpinBox()
        self.image_size.setRange(0, 2048)
        self.image_size.setSingleStep(32)
        self.image_size.setSpecialValueText("from checkpoint")
        self.repo = QLineEdit(DEFAULT_REPO)
        self.token = QLineEdit()
        self.token.setEchoMode(QLineEdit.EchoMode.Password)
        self.token.setPlaceholderText("Hugging Face token (or $HF_TOKEN / hf auth login)")
        self.upload = QCheckBox("Upload after checking")
        self.upload.setChecked(True)
        self.publish_button = button("Build release", "Accept", self.run_publish)
        hub.body.addLayout(hbox(field("Variant", self.variant),
                                field("Image size", self.image_size),
                                field("Repository", self.repo)))
        hub.body.addLayout(hbox(field("Token", self.token), self.upload, None,
                                self.publish_button))
        hub.body.addWidget(label(
            "The release is rebuilt from the checkpoint, reloaded and compared with the "
            "model's own detections before any SHA-256 is recorded. The token is used for "
            "this upload only and never saved.", "Faint", wrap=True))
        self.files = QTableWidget(0, 2)
        self.files.setHorizontalHeaderLabels(["File", "SHA-256"])
        header = self.files.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.files.verticalHeader().setVisible(False)
        self.files.setMaximumHeight(140)
        hub.body.addWidget(self.files)
        self.body.addWidget(hub)

        log = Card("Activity")
        self.log = LogView(150)
        log.body.addWidget(self.log)
        self.body.addWidget(log)
        self._format_changed()

    def refresh(self) -> None:
        self.picker.refresh()

    def _format_changed(self, *_: object) -> None:
        fmt = self.format.currentData()
        self.half.setEnabled(fmt == "openvino")
        self.dynamic.setEnabled(fmt in ("onnx", "openvino"))
        notes = {
            "openvino": "Needs the openvino package (pip install "
                        "'lofop-models-generator[export]').",
            "litert": "Needs ai-edge-torch (pip install 'lofop-models-generator[export]').",
            "torchscript": catalog.TORCHSCRIPT_NOTE,
        }
        self.format_note.setText(notes.get(fmt, ""))

    def _busy(self) -> bool:
        return self.job is not None and self.job.running

    def cancel(self) -> None:
        if self.job is not None:
            self.job.cancel()

    def _start(self, what: str, fn, *args, done, **kwargs) -> None:
        self.job = ProcessJob(fn, *args, parent=self, **kwargs)
        self.job.progress.connect(lambda message: (self.log.add(str(message)),
                                                   self.task_bar.set(None, str(message))))
        self.job.finished.connect(lambda result: (self._idle(), self.task_bar.finish(""),
                                                  done(result)))
        self.job.failed.connect(lambda message: self._failed(what, message))
        self.job.cancelled.connect(lambda: (self._idle(),
                                            self.task_bar.finish(f"{what} cancelled"),
                                            self.log.add(f"{what} cancelled")))
        self.export_button.setEnabled(False)
        self.publish_button.setEnabled(False)
        self.open_folder.setVisible(False)
        self.task_bar.start(f"{what}…")
        self.log.add(f"{what}…")
        self.job.start()

    def _idle(self) -> None:
        self.export_button.setEnabled(True)
        self.publish_button.setEnabled(True)

    def _failed(self, what: str, message: str) -> None:
        self._idle()
        self.task_bar.fail(f"{what} failed: {message}")
        self.log.add(f"{what} failed: {message}")

    def _show_output(self, path: Path) -> None:
        self.last_output = Path(path)
        self.open_folder.setVisible(True)

    def _open_folder(self) -> None:
        if self.last_output is None:
            return
        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices

        folder = self.last_output if self.last_output.is_dir() else self.last_output.parent
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

    def run_export(self) -> None:
        path = self.picker.path()
        if not path or self._busy():
            return
        fmt = self.format.currentData()
        suffix = next(s for name, _, s in catalog.EXPORT_FORMATS if name == fmt)
        source = Path(path)
        tag = "-fused" if self.fuse.isChecked() else ""
        out = self.state.home / "exports" / f"{source.parent.name}-{source.stem}{tag}{suffix}"
        data = self.state.dataset.data if self.state.dataset else None
        options = dict(fmt=fmt, out=out, fuse=self.fuse.isChecked(),
                       half=self.half.isChecked(), dynamic=self.dynamic.isChecked(),
                       device=self.state.inference_device(), data=data)

        def done(written: Path) -> None:
            self.task_bar.finish(f"exported to {written}")
            self.log.add(f"export done: {written}")
            self._show_output(written)

        self._start(f"exporting {source.name} to {fmt}", tasks.export_model, path, done=done,
                    **options)

    def run_publish(self) -> None:
        path = self.picker.path()
        if not path or self._busy():
            return
        source = Path(path)
        out_dir = self.state.home / "releases" / source.parent.name
        options = dict(variant=self.variant.text().strip() or None,
                       image_size=self.image_size.value() or None, out_dir=out_dir,
                       repo=self.repo.text().strip() or DEFAULT_REPO,
                       token=self.token.text().strip(), upload=self.upload.isChecked())

        def done(result: dict[str, Any]) -> None:
            self.token.clear()
            self.show_release(result["release"])
            for url in result["urls"]:
                self.log.add(f"uploaded {url}")
            self.log.add(f"release ready in {out_dir}")
            self.task_bar.finish(f"release ready in {out_dir}")
            self._show_output(out_dir)

        self._start(f"building a release from {source.name}", tasks.publish, path, done=done,
                    **options)

    def show_release(self, release: Any) -> None:
        self.files.setRowCount(0)
        for name, digest in release.checksums.items():
            row = self.files.rowCount()
            self.files.insertRow(row)
            self.files.setItem(row, 0, QTableWidgetItem(name))
            self.files.setItem(row, 1, QTableWidgetItem(digest))
