# Changelog

## Unreleased

### Removed

- **LF-BACKV3 and DEIMv2** are gone from the notebooks, `lmg.colab` and the teacher check. LF-BACKV3 uses weights under Meta's DINOv3 License; the DEIMv2 License allows non-commercial use only. LOFOP 1.3.2 still lists both, so `lmg.catalog.REFUSED_PREFIXES` refuses them by name.
- **TensorRT export**, with the FP16 / INT8 options that only it had. TensorRT is under NVIDIA's proprietary licence. ONNX files run on NVIDIA GPUs with ONNX Runtime. `lmg.catalog.REFUSED_FORMATS` refuses the format by name, also with LOFOP 1.3.2, which still has it. The `int8` arguments of `lmg.tasks.export_model` and `lmg.parity.precision_of` are gone; the INT8 task gate in `lmg.parity.check` stays for ONNX files you quantise yourself.

### Fixed

- Benchmarking a pretrained adapter (RT-DETR, D-FINE, RF-DETR) failed with an `AttributeError`; it now measures the adapter's network.

### Added

- **Simple class-incremental Colab notebook** `notebooks/lofop_simple_colab.ipynb`. Stage 1 trains the first 10 classes; every fine-tune adds the next 10 and keeps the classes the model knows.
  - **Training:** one line per epoch with every loss term, validation mAP and learning rate; an optional teacher for distillation.
  - **Saving:** each stage saves `stage<N>_<classes>cls_<model>.pt` automatically, adapters included. The adapter's weight files are packed inside the `.pt`.
  - **Graphs:** one per loss term, validation and learning rate.
  - **Prediction:** a photo or video from your computer, a webcam photo, or the live webcam in Colab.
  - **Export and download:** ONNX (checked torch-free), `.pt`, OpenVINO, TorchScript, LiteRT, each in its own folder.
  - **Fine-tuning:** loads a saved `.pt` from this session, an upload or Drive. The data comes from the same dataset, COCO128, COCO val2017, Kaggle, a zip or a folder.
- **`lmg.colab`**, the tested helpers behind that notebook: dataset loading, class stages (`class_plan`, `next_stage_classes`, `stage_split`), `EpochPrinter`, `train`, `save_pt` / `load_pt`, `add_classes` (grows a native class head and keeps every weight that fits), graphs, photo / video / webcam prediction, `export` and `download`.
- **End-to-end Colab notebook** `notebooks/lofop_end_to_end_colab.ipynb`. It runs train, predict, export, load, fine-tune, predict and export in one notebook.
  - **Models:** every trainable LOFOP model, native or adapter (RT-DETR, RF-DETR, D-FINE).
  - **Distillation:** an optional teacher, through `lmg.distill.TeacherGuide`.
  - **Datasets:** COCO128, a COCO128 class subset, Pascal VOC, Kaggle (through `kagglehub`), or a COCO / YOLO / VOC zip or folder.
  - **Prediction:** on dataset images, uploaded images and video, with charts.
  - **Export:** to every LOFOP format. The ONNX file is checked on the torch-free runtime.
  - **Model files:** a native model saves as a `.pt`. Adapter weights are packed with their name and classes into one `.lofop.zip`, which the notebook loads back from Colab, Drive or an upload from your computer.

## 0.4.0 - 2026-12-16

### Added

- **Export parity gate** (`lmg.parity`). Every export now runs the written file and the
  unfused checkpoint on up to 16 images of the chosen dataset (random images when none
  is chosen) and saves `<file>.parity.json`. FP32 and FP16 exports pass a numeric gate:
  the largest scaled output difference is within 1e-3 (FP16: 1e-2), and every detection
  in either output has a same-class match at IoU ≥ 0.9 in the other, so extra detections
  are flagged as well as missing ones. INT8 models use a task gate: a two-way match rate
  of at least 0.9 and an mAP@50:95 drop of at most 0.01. All limits are configurable in
  `ParityConfig`. A failed gate fails the export. TensorRT engines are reported as
  skipped, and an INT8 check with no PyTorch detections to compare as inconclusive, not
  passed.
- **Teacher weight sources.** The teacher list shows each teacher's licence and the
  source of its weights (`rtdetr-l` loads `PekingU/rtdetr_r50vd`, the Apache-2.0
  original), and every run records both in `session.json`. The page states what the
  licence filter does not cover: data provenance and the status of distilled weights.
- **Benchmark protocol.** Every benchmark records how it was timed (batch 1, 3 warm-up
  runs, median of 10, random input, network forward only, FP32, image size, CPU threads,
  CUDA device). The INT8 size is marked "(est.)": it is one byte per parameter, not a
  measured file.
- **Tests workflow** (`.github/workflows/tests.yml`): ruff, `--self-test`, pytest and the
  scripting example on Python 3.10 and 3.12 with CPU PyTorch on every push.
- `examples/scripting_api.py`, `docs/INSTALL.md`, `CONTRIBUTING.md`, `CITATION.cff`, and
  README sections on the quick start, scripting API, licence policy, export limits and
  citing.

### Changed

- **One run-name convention** (`lmg.naming`): `<variant>-DD-MM-YYYY` with the `lofop-`
  prefix dropped, `-2`, `-3` … on the same day, and `<run>-ft-DD-MM-YYYY` for fine-tunes.
  A typed name must follow it, and starting a run whose folder exists is refused.
- **TorchScript is marked deprecated** in the export list and notes, as it is in PyTorch.
- **Minimum versions:** `lofop>=1.3.2` (1.3.1 lacks what the parity gate needs) and
  `PySide6>=6.8` (needed by the scrolling tests), both found by installing the declared
  minimums. The package licence is an SPDX expression.

### Fixed

- Each LOFOP log line from a worker process appeared twice in the job log (export and
  every other job). Worker processes now forward the `lofop` logger once.

## 0.3.0 - 2026-12-16

### Added

- **Windows installer and automated releases.** `packaging/build_windows.ps1` builds the
  one-folder app `dist/LOFOP-Models-Generator/LOFOP-Models-Generator.exe` with PyInstaller,
  self-tests it, compiles `packaging/lofop_setup.iss` with Inno Setup 6 into
  `dist/installer/LOFOP-Models-Generator-v<version>-win64-setup.exe` and writes SHA256
  checksums. When the compressed app is too large for one setup file, the payload is split
  into `-1.bin`, `-2.bin` … parts of under 2 GB that ship next to the `.exe`. A version tag
  `vX.Y.Z` runs `.github/workflows/release-windows.yml`, which does the same on a Windows
  runner and publishes the installer and checksums as a GitHub Release.

- **Google Colab notebooks** in `notebooks/`:
  - `train_coco128_colab.ipynb` trains a LOFOP student on COCO128 on Colab's GPU, with
    the studio's CUDA gate and optional teacher distillation, then evaluates, shows
    predictions, exports a fused ONNX model, checks it torch-free and saves the run.
  - `model_zoo_test_colab.ipynb` opens, runs, times and (for native models) exports
    every model in `lofop.list_models()`, and writes one report table.
  - `train_and_finetune_colab.ipynb` trains a model and then fine-tunes it in one
    Google Drive project folder, resumable across Colab runtimes: the full training
    state is saved atomically after every epoch and every few minutes inside long
    epochs, the run saves and stops before the runtime's time budget ends, and Run all
    on a new runtime skips finished stages and resumes the current one at the saved
    epoch and batch. A project refuses to continue with changed model or data settings.
  - `finetune_colab.ipynb` fine-tunes every trained `best.pt` it finds (the training
    notebook's runs included) and the pretrained RT-DETR / RF-DETR / D-FINE / DEIMv2
    models named, on a COCO128 subset with new classes or your own COCO / YOLO dataset.
    A class change rebuilds the class head and keeps every other weight and the rows of
    shared classes. Each model is scored before and after, exported to ONNX, and listed
    in one comparison table. The training notebook links to it.

- **Validate & Predict → Error Analysis.** After **Evaluate**, an Error Analysis panel
  lists the model's mistakes on the val split: **False positives**, **False negatives**,
  **Class confusion** and **Low-confidence hits**, with counts, a class filter and sorting
  (highest-confidence false positives first, lowest-IoU misses first). Selecting a finding
  shows the image twice, ground truth and predictions, colour-coded with IoU and confidence
  badges; IoU, confidence and the low-confidence band are adjustable.
  **Export hard examples** writes the images behind the shown findings, with their labels,
  as a new COCO or YOLO dataset in `~/LOFOP-Studio/datasets/<dataset>-hard-examples/`
  (never overwriting; a `-2`, `-3` … folder is used instead), and **Fine-tune on these**
  opens Train & Distill in Fine-tune mode with that dataset and the evaluated checkpoint.

### Changed

- **One version number everywhere.** `src/lmg/__init__.py` is the only place the version
  is written: `pyproject.toml` reads it (`dynamic = ["version"]`), the window title shows
  `LOFOP Models Generator vX.Y.Z`, the executable's Windows version resource is generated
  from it (`packaging/make_version_info.py`), and the build passes it to Inno Setup
  (`AppVersion`, which the script requires). The release workflow refuses a tag that does
  not match it.
- The installer is now published by "LOFOP Project", installs to
  `{autopf}\LOFOP Models Generator` (per user, or for all users when chosen in the
  dialog), adds a Start-menu shortcut and an uninstall entry, offers an optional desktop
  shortcut and uses LZMA2 ultra64 solid compression. It keeps the same AppId, so it
  upgrades an earlier LOFOP Studio installation in place; runs and datasets in
  `%USERPROFILE%\LOFOP-Studio` are never touched.

### Fixed

- **Validate & Predict → Predict:** a **Stop** button appears while a webcam or video is
  open. It ends the live inference loop, releases the capture (`cv2.VideoCapture.release()`,
  so the webcam is free and its light goes off) and resets the preview. **Pause** still
  keeps the camera for a quick resume. Switching to another page now releases a webcam
  (a video only pauses), and closing the window releases whatever is open.
- **Live Dashboard → Benchmark:** the column headers were centred while the values were
  left-aligned, so every header looked shifted right of its column. Headers and cells are
  now both left-aligned with the same padding. **Measure** also reports **mAP@50** and
  **mAP@50-95**, evaluated on the val split of the dataset selected in Datasets (on CUDA
  when present). Without a dataset with a val split, or when the dataset's classes are not
  the model's, both read `N/A` and the note under the table says why.
- **Mouse wheel on the Datasets and Live Dashboard pages.** The charts took every wheel
  event to zoom, so with the pointer over a chart (most of the Live Dashboard) the page
  could not be scrolled. The wheel now always scrolls the page; Ctrl+wheel still zooms
  the live charts. **Boxes per class (train)** lists every class (it stopped at 40) and
  grows 22 px per class, so the 80 COCO class labels no longer overlap or clip; the page
  scrolls through it.
- **Train & Distill:** when **Start training** is disabled, a line under the buttons (and
  the button's tooltip) now says why: no CUDA GPU, a run in progress, no dataset ("Load
  or select a dataset in the Datasets tab to start training") or no checkpoint chosen to
  fine-tune. **Resume** is unaffected. The **Run name** is filled in as
  `<variant>-DD-MM-YYYY` (`n-15-12-2026`; a fine-tune is `<run>-ft-DD-MM-YYYY`), follows
  the variant until you type your own name, and gets `-2`, `-3`, ... when that run
  folder already exists. Clearing the field brings the automatic name back.
- Teacher distillation was slow and kept the CPU at 100%. Each training batch was sent
  to the teacher one image at a time: copied off the GPU, converted to a picture,
  preprocessed on the CPU and run alone. RT-DETR teachers now run once per batch,
  entirely on the GPU, with the same detections (a test compares both paths).
- The venv setup script installs PyTorch 2.6 or newer (CUDA 12.6 build), which the
  teachers need, and checks that LOFOP Studio is closed before updating.

## 0.2.0

### Added

- **Fine-tuning.** Train & Distill can start from a model you trained before (`best.pt`
  or `last.pt`) instead of fresh weights.
  - The card shows the checkpoint's variant, classes, image size, epochs and best mAP.
  - With different dataset classes, a new head is built and every weight that still
    fits is kept.
  - Optional frozen backbone.
  - Gentler defaults: learning rate 0.001, 30 epochs.
  - Each fine-tune writes a new `<run>-ft-<date>-<time>` run.
- A finished training run shows **Fine-tune this model** and **Validate** (which opens
  Validate & Predict with that `best.pt` selected).
- **Dataset download progress**: bytes done of the total, speed, time left, and the
  current file with its own progress. Extracting and preparing are shown too.
- **Cancel** for every long job: downloads, dataset checks, previews, evaluation,
  benchmarks, exports and uploads.
  - These jobs now run in a worker process, so cancelling stops them at once.
  - A cancelled download shows **Resume download** and continues from the partial file.
- **Show in folder** after an export or release.
- `lofop-studio --self-test report.json`: a headless check of the app, the GPU probe and
  the worker processes.
- Windows installer: a PyInstaller spec, an Inno Setup script and
  `packaging/build_windows.ps1`. See [docs/BUILD_WINDOWS.md](docs/BUILD_WINDOWS.md).
- App icon and the `docs/images` screenshots.

### Fixed

- Hub dataset tiles never showed **ready** and hub datasets could not be loaded.
  `prepared_dataset` and `dataset_root` are now imported from `lofop.data.hub`.
- COCO 2017 could not be used for training: its two flat (zero-height) boxes counted as
  blocking errors. A few flat boxes (at most 0.1% of all boxes) are now warnings, since
  training never matches a box without area. Other errors still block.
- Validate & Predict showed an empty results area before the first evaluation. A short
  hint shows instead.
- The class distribution chart showed an empty frame before a dataset was checked.
- Download sizes on the hub tiles now use the same units as the download progress.
- Cards in long pages could be squeezed below their natural height, which clipped
  inputs such as the fine-tune checkpoint picker.
- Windowed launches (no console) no longer fail when a library writes to stdout. Output
  goes to `~/LOFOP-Studio/logs/studio.log`.

## 0.1.0

- First release: Datasets, Train & Distill (CUDA only, optional teacher distillation,
  pause and resume), Live Dashboard, Validate & Predict, Export & Publish.
