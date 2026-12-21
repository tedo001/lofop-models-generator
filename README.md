# LOFOP Models Generator

[![Tests](https://github.com/tedo001/lofop-models-generator/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/tedo001/lofop-models-generator/actions/workflows/tests.yml)

A desktop studio for building [LOFOP](https://github.com/tedo001/LOFOP) detection
models. It covers datasets, CUDA training with optional teacher distillation, live
telemetry, validation, export and publishing to the LOFOP weights hub, all in one
PySide6 app.

**Who it is for:** people who need a small, deployable object detector for their own
classes and would rather not write a training script: engineers in applied projects,
students, and researchers who want a repeatable train → check → export path. Every
step the window performs is also a plain Python function (see
[Scripting API](#scripting-api)).

```bash
git clone https://github.com/tedo001/lofop-models-generator
cd lofop-models-generator
pip install .
lofop-studio            # or: python -m lmg
```

Requires Python ≥ 3.10 and **LOFOP ≥ 1.3.2** (resumable stops, per-batch events,
training hooks, and the output comparison the parity gate uses). [docs/INSTALL.md](docs/INSTALL.md) records a tested clean install, the
minimum versions that were checked, and how to verify an install with `--self-test`.

**Windows, from source:** `. .\scripts\setup_venv_gpu.ps1` creates and activates a
GPU environment (`venv_gpu`) and checks the GPU; [docs/WINDOWS_SETUP.md](docs/WINDOWS_SETUP.md)
also covers how to make training fit the time you have.

**Windows installer:** [docs/BUILD_WINDOWS.md](docs/BUILD_WINDOWS.md) shows how to build
`LOFOP-Models-Generator-v<version>-win64-setup.exe` with PyInstaller and Inno Setup
(one script, `packaging\build_windows.ps1`). The installed app needs no Python. Ready-made
installers are attached to each [GitHub Release](https://github.com/tedo001/lofop-models-generator/releases).

<p align="center">
  <img src="docs/images/fine-tune.png" width="49%" alt="Train & Distill: fine-tuning a trained model">
  <img src="docs/images/dashboard.png" width="49%" alt="Live Dashboard">
</p>

## Google Colab notebooks

No GPU at home? Six notebooks in [`notebooks/`](notebooks/) run in Google Colab's free
GPU runtime (*Runtime → Change runtime type → T4 GPU*). They use LOFOP and the studio's
headless helpers (the CUDA gate and teacher distillation); the desktop UI is not needed.

| Notebook | What it does | Open |
|---|---|---|
| [`lofop_simple_colab.ipynb`](notebooks/lofop_simple_colab.ipynb) | **The simplest start: 10 classes, then 10 more with every fine-tune.** Pick a model (native or an RT-DETR / RF-DETR / D-FINE adapter), a dataset (COCO128, COCO val2017, Kaggle, a zip or a folder) and an optional teacher for distillation. Stage 1 trains the first 10 classes and prints **one line per epoch** with every loss term, the validation mAP and the learning rate. It then **saves `stage1_10cls_<model>.pt` automatically** and draws **one graph per loss term**. Prediction runs on a **photo or video from your computer, a webcam photo, or the live webcam**. Export goes to ONNX (checked torch-free), `.pt`, OpenVINO and more, then **downloads**. Fine-tuning **loads a saved `.pt`** (this session, an upload or Drive), **adds the next 10 classes** while keeping the known ones, and saves `stage2_20cls_<model>.pt`, `stage3_30cls_...`. Each stage gets the same predict and export cells; one switch runs all remaining stages. Built on `lmg.colab`. | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tedo001/lofop-models-generator/blob/main/notebooks/lofop_simple_colab.ipynb) |
| [`lofop_end_to_end_colab.ipynb`](notebooks/lofop_end_to_end_colab.ipynb) | **The whole life of one model in one notebook.** Part A trains **any trainable LOFOP model**: native `lofop-*`, `lf-detr-*`, `lf-backv3-*` and `-v1` models, or an RT-DETR / RF-DETR / D-FINE **adapter**. It trains on COCO128, a COCO128 class subset, Pascal VOC, a **Kaggle** dataset (`kagglehub`), or your own COCO / YOLO / VOC zip or folder, with an optional teacher for distillation. It plots the curves, evaluates, and predicts on dataset images, **images you upload** and **a video** (an annotated MP4 plus per-frame charts). It then exports to ONNX / OpenVINO / LiteRT / TorchScript / TensorRT, checks the ONNX file torch-free, and saves the model file. That file is a `.pt` for a native model and a `.lofop.zip` for adapter weights. Part B **loads a model**: the one just trained, a file uploaded from your computer, a file in Colab or Drive, or a pretrained zoo model. It **fine-tunes** that model on COCO128 or a Kaggle dataset (new classes get a new head), compares the scores before and after, then predicts and exports again. | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tedo001/lofop-models-generator/blob/main/notebooks/lofop_end_to_end_colab.ipynb) |
| [`train_coco128_colab.ipynb`](notebooks/train_coco128_colab.ipynb) | Downloads and previews **COCO128**, trains a student (`lofop-n/s/m/ex`, `lofop-mb-n/s`, `lf-detr-n/s`, `lf-backv3-t/s`) with optional RT-DETR / RF-DETR teacher distillation, plots the curves, evaluates, shows predictions, exports a fused ONNX model and checks it on the torch-free runtime, then saves the run to Google Drive or a zip. | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tedo001/lofop-models-generator/blob/main/notebooks/train_coco128_colab.ipynb) |
| [`model_zoo_test_colab.ipynb`](notebooks/model_zoo_test_colab.ipynb) | Tests **every model in `lofop.list_models()`**: opens it, runs it on COCO images (OCR models on a rendered text page, Grounding DINO with your text prompts), times it, counts parameters, exports the native models to ONNX and checks them torch-free, and writes one report table (`zoo_report.csv`) plus a latency chart. A failing model is recorded and the run continues. | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tedo001/lofop-models-generator/blob/main/notebooks/model_zoo_test_colab.ipynb) |
| [`train_and_finetune_colab.ipynb`](notebooks/train_and_finetune_colab.ipynb) | **Trains a model, then fine-tunes it**, in one project folder on Google Drive, **safe against Colab disconnects**: every epoch saves the full training state (`last.pt`: weights, optimizer, learning-rate schedule, AMP scaler, EMA, position) and `best.pt` atomically to Drive, long epochs also save every `SAVE_EVERY_MINUTES`, and the run saves and stops by itself before `SESSION_HOURS`. Reconnect and *Run all*: finished stages are skipped and the stage in progress resumes at the saved epoch and batch. Ends with curves across all sessions, evaluation, predictions and an ONNX export. | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tedo001/lofop-models-generator/blob/main/notebooks/train_and_finetune_colab.ipynb) |
| [`finetune_colab.ipynb`](notebooks/finetune_colab.ipynb) | Fine-tunes **every model you trained** (each `best.pt` under a folder, such as the training notebook's Drive runs: `lofop-*`, `lf-detr-*`, `lf-backv3-*`, `-v1`, detection, segmentation and pose) and the **pretrained RT-DETR / RF-DETR / D-FINE / DEIMv2** models you name, on a COCO128 demo subset with new classes or your own COCO / YOLO dataset (zip upload or Drive folder, Roboflow exports included). With new classes each native model gets a new class head and keeps every other weight plus the rows of the classes both datasets share. Scores each model before and after, exports to ONNX, and writes one comparison table (`finetune_report.csv`). | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tedo001/lofop-models-generator/blob/main/notebooks/finetune_colab.ipynb) |

Training in the notebook follows the studio's rule: it runs only on CUDA and stops with
an explanation on a CPU runtime. COCO128 has 128 images: it checks the pipeline end to
end; train on `coco` for a real model. The native LOFOP models have no published COCO
weights yet, so the zoo test runs them with random weights (it proves they build,
predict and export, not their accuracy). `lf-backv3-*` weights are Meta's DINOv3 weights
(DINOv3 License, not Apache-2.0, gated on the Hugging Face Hub): set `HF_TOKEN` after
accepting the licence to train them; without it, the zoo test builds them from random weights.

## Five-minute quick start

Each workspace on its own, in the order a project uses them. Steps marked *GPU* need a
CUDA GPU; everything else also runs on a CPU.

1. **Datasets.** Choose `coco128` and press **Download** (about 0.27 GB, most of it the
   COCO 2017 annotation archive). When it finishes, the health cards, class chart and
   augmented preview fill in. For your own data, point the local-dataset card at a COCO,
   YOLO or VOC folder and press **Load & check**.
2. **Train & Distill** (*GPU*). Keep student `lofop-n`, pick the 30-epoch preset and,
   optionally, teacher `rtdetr-l`. The run name fills itself in (`n-DD-MM-YYYY`). Press
   **Start training**; **Pause after this epoch** and **Resume** work at any point.
3. **Live Dashboard.** Watch mAP, losses, learning rate, VRAM and img/s update each
   epoch. **Measure** on the Benchmark card times the selected checkpoint; the timing
   protocol is printed under the table.
4. **Validate & Predict.** **Load model** on a `best.pt`, press **Evaluate** for
   per-class AP and the confusion matrix; the **Error Analysis** panel then lists false
   positives and misses. **Open…** a photo, folder or video to see predictions.
5. **Export & Publish.** Choose ONNX, press **Export**. The parity gate compares the file
   with the checkpoint and writes `<file>.parity.json` next to it; a failed gate fails
   the export.

Without a GPU, steps 1, 3 (benchmark), 4 and 5 still work on any checkpoint you have,
for example one trained in the [Colab notebooks](#google-colab-notebooks).

## Scripting API

The window calls plain functions in `lmg.tasks`, `lmg.parity` and `lmg.naming`; scripts
can call them too. [`examples/scripting_api.py`](examples/scripting_api.py) runs on a CPU
in seconds, and the test workflow runs it on every push:

```python
from lofop import LOFOP
from lmg import naming
from lmg.tasks import export_model

run = naming.run_name("lofop-n", runs_root)            # "n-16-12-2026"
LOFOP("lofop-n", image_size=64, class_names=["circle", "square"]).save(runs_root / run / "best.pt")
onnx = export_model(str(runs_root / run / "best.pt"), fmt="onnx", out=out / "model.onnx",
                    fuse=True, half=False, int8=False, dynamic=False, device="cpu",
                    data=None, progress=print, parity=True)   # raises if parity fails
```

Other entry points: `lmg.tasks.download_dataset`, `check_dataset`, `evaluate`,
`benchmark` and `publish`; `lmg.parity.check` for any exported file; and
`lmg.workers.training.TrainingSession` for training (CUDA only). The docstrings form the API
reference; [CONTRIBUTING.md](CONTRIBUTING.md#api-reference) shows how to build it as HTML.

## Licence policy

- **Students are LOFOP-native.** Every student the studio trains is a LOFOP architecture
  (`lofop-*`, `lofop-mb-*`, `lf-detr-*`) under Apache-2.0.
- **Teachers must be Apache-2.0.** Only `rtdetr-l`, `rtdetr-x`, `rfdetr-medium` and
  `rfdetr-large` are offered. The teacher list shows each one's licence and the source of
  its weights (`rtdetr-l` loads `PekingU/rtdetr_r50vd`, the Apache-2.0 original), and
  every run records both in `session.json`.
- **DINOv3 models are never teachers.** `lf-backv3-*` and `deimv2-*` use Meta's DINOv3
  weights under the DINOv3 License, not Apache-2.0. They are refused as teachers; the
  Colab notebooks can train `lf-backv3-*` students only after you accept that licence.
- **What the filter does not cover.** It checks each teacher's declared weight licence.
  It does not check the provenance of the data the weights were trained on, or the legal
  status of weights distilled from them. Those remain your responsibility.

## Export backends and their limits

| Backend | Precision | Checked by the parity gate | Limits |
|---|---|---|---|
| ONNX | FP32 | Yes, numeric gate (max scaled difference ≤ 1e-3, two-way detection match) | — |
| OpenVINO | FP32 / FP16 | Yes, numeric gate (FP16 limit 1e-2) | Needs `pip install ".[export]"`. FP16 box coordinates below one pixel can differ by more than 1e-2 in absolute terms while every detection still matches, so an FP16 export can fail the gate. |
| LiteRT | FP32 | Yes, numeric gate | Needs `ai-edge-torch` (`.[export]`). |
| TensorRT | FP16 / INT8 | Skipped (reported as skipped, not passed) | An engine runs only on the GPU it was built for; INT8 needs calibration images from a dataset. |
| TorchScript (deprecated) | FP32 | Yes, numeric gate | Deprecated in PyTorch (`torch.jit.trace` and `torch.jit.script` warn). Kept for existing pipelines; prefer ONNX, OpenVINO or LiteRT. |

The gate runs the exported file and the unfused checkpoint on up to 16 images of the
chosen dataset (random images when none is chosen; the report says which). FP32 and FP16
exports pass the **numeric gate**: the largest output difference is within the limit and
every detection in either output has a match of the same class at IoU ≥ 0.9 in the other.
INT8 models are checked with the **task gate** instead: a two-way match rate of at least
0.9 and an mAP@50:95 drop of at most 0.01; when PyTorch makes no detections on the
images, the report says *inconclusive* rather than passed. All limits are fields of
`lmg.parity.ParityConfig`.

## Training needs an NVIDIA GPU

Training runs **only on CUDA** (`device="cuda"`). It never falls back to the CPU.

- The app checks `torch.cuda.is_available()` at startup and again right before every run.
- Without CUDA, **Start training** and **Resume** stay disabled. A red banner explains
  why and shows the `lofop doctor` report.
- If `nvcc` is on `PATH` (or in `CUDA_HOME`), the app builds LOFOP's native CUDA kernels
  at startup (`build_native(cuda=True)`). The header badge shows the active ops backend.
- CUDA mixed precision (AMP, FP16) is on by default.

Validation, prediction and export use CUDA when it is present. Otherwise they run on
the CPU, and the page says so.

Install a CUDA build of PyTorch first, for example:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
```

## Workspaces

| Workspace | What it does |
|---|---|
| **Datasets** | One-click download and preparation of `coco128`, `coco` 2017, `voc` and `objects365`, with live progress (bytes done of the total, speed, time left, current file) and **Cancel**; a cancelled download resumes where it stopped. Also loads local COCO, YOLO or VOC folders. Each dataset gets health cards (`validate_dataset`, `compute_stats`), a class-distribution chart and an augmented `preview_batch`. |
| **Train & Distill** | Students: `lofop-n/s/m/ex/seg/pos`, `lofop-mb-n/s`, `lf-detr-n/s/ex/seg`. Settings: image size, batch, gradient accumulation (effective batch shown), learning rate, AMP, epoch presets 30/100/300 or custom. Optional teacher: `rtdetr-l`, `rtdetr-x`, `rfdetr-medium` or `rfdetr-large` (Apache-2.0), running in FP16 under `no_grad`. Pause after the epoch, pause now, and resume. **Fine-tune** a model you trained before, optionally with a frozen backbone. |
| **Live Dashboard** | Charts: mAP@50:95, mAP@50, precision, recall and F1; total, box, cls, DFL and distillation losses; learning rate, CUDA VRAM and img/s. Also shows ETA and a benchmark table: params, GFLOPs, CUDA FPS, FP32 and INT8 size. |
| **Validate & Predict** | `evaluate()` with per-class AP, a confusion matrix and an optional teacher-vs-student comparison. Playground for photos, folders, videos and webcam 0, with a confidence slider, class filter, play/pause and scrub bar, and an annotated view side by side with the original. |
| **Export & Publish** | Optional `fuse()`, then ONNX, TensorRT (FP16/INT8, calibrated on your dataset), OpenVINO, LiteRT or TorchScript (deprecated), each followed by the [parity gate](#export-backends-and-their-limits). Publishing builds a checked fused `.pt` + `.onnx` release with SHA-256 sums and uploads it to `tedo001/LOFOPV1-WEIGHTS` (or your own repository). |

### Screenshots

| | |
|---|---|
| ![Dataset download with progress](docs/images/datasets-download.png) | ![Dataset health and preview](docs/images/datasets.png) |
| Download progress, speed and time left, with Cancel | Health cards, class distribution, augmented preview |
| ![Train & Distill](docs/images/train.png) | ![Training finished](docs/images/train-finished.png) |
| A new model: student, settings, teacher | A finished run offers **Fine-tune this model** and **Validate** |
| ![Fine-tune](docs/images/fine-tune.png) | ![Live Dashboard](docs/images/dashboard.png) |
| Fine-tuning a trained `best.pt` | Live Dashboard |
| ![Validate & Predict](docs/images/validate.png) | ![Export & Publish](docs/images/export.png) |
| Validate & Predict | Export & Publish |
| ![Dark theme dashboard](docs/images/dark-dashboard.png) | ![Dark theme fine-tune](docs/images/dark-fine-tune.png) |
| Dark theme | Dark theme |

### Fine-tuning a trained model

On **Train & Distill**, switch **Start from** to **Fine-tune a trained model**, or press
**Fine-tune this model** when a run finishes. Then:

1. Pick a `best.pt` or `last.pt` (any run in the studio, or **Browse…**). The card shows
   its variant, classes, image size, epochs and best mAP.
2. Choose the dataset to fine-tune on. If its classes match the checkpoint's, the whole
   model keeps its training. If they differ, a new classification head is built for the
   new classes and every weight that still fits (backbone, neck, box layers) is copied.
3. Optionally **Freeze the backbone**: only neck and head train. This is faster, uses
   less GPU memory and suits small datasets.
4. The learning rate drops to 0.001 and the epochs to 30 (switching back to **New
   model** restores your values unless you changed them). Teacher distillation still
   works.

A fine-tune writes a new run, `<original>-ft-DD-MM-YYYY`. The original run is never
changed. Fused (inference-only) checkpoints are refused. Fine-tuning runs on CUDA only,
like all training.

### Cancel anything that takes time

Dataset downloads, health checks, preview rendering, evaluation, benchmarks, exports
and uploads run in a separate worker process with a progress bar and a **Cancel**
button. Cancel stops the worker at once and leaves the app ready for the next job.
Closing the window stops every worker. Training has its own **Pause** buttons (below).

### Pause and resume

**Pause after this epoch** finishes the epoch, validates and saves `last.pt`.
**Pause now** stops after the current optimizer step.

Either way, `last.pt` holds everything needed to continue:

- weights, optimizer, learning-rate schedule, AMP scaler and EMA;
- the position in the epoch and the shuffling seed.

**Resume** continues from that exact step. The resumed weights equal those of an
uninterrupted run: LOFOP's test suite checks this. The one exception is random
augmentation, which is not replayed. Dashboard curves continue across the pause.

Runs are named `<variant>-DD-MM-YYYY`, with the `lofop-` prefix dropped (`lofop-n` trained on
16 December 2026 is `n-16-12-2026`; a second run that day is `n-16-12-2026-2`), and a
fine-tune of run `R` is `R-ft-DD-MM-YYYY`. A typed name must follow the same pattern, and
an existing run is never overwritten. Every run lives in `~/LOFOP-Studio/runs/<name>/`, or
under `$LMG_HOME` if set. Each
run folder holds `session.json`, `last.pt`, `best.pt` and `telemetry.json`.

### Teacher distillation

Choosing a teacher adds two terms:

- **Box distillation** (detection students): confident teacher boxes that the ground
  truth does not already cover become extra targets.
- **Soft-logit distillation** (dense-head `lofop-*` students): a `distill` loss
  pulls the student's class logits inside each teacher box towards the teacher's
  score.

Only classes whose names the teacher and student share are distilled. Non-Apache
RF-DETR weights (`atto`, `femto`, `pico`, `xl`, `2xl`) are never offered, and LOFOP's
own guardrail refuses them as well.

## Development

```bash
pip install -e ".[dev]"
QT_QPA_PLATFORM=offscreen pytest
ruff check .
```

[CONTRIBUTING.md](CONTRIBUTING.md) explains the conventions. The
[Tests workflow](.github/workflows/tests.yml) runs ruff, the self-test, the pytest suite
and the scripting example on Python 3.10 and 3.12 with the CPU build of PyTorch on every
push. The scripts behind the paper's examples are in [`experiments/`](experiments/).

The tests need no GPU. They replace the CUDA checks and train a tiny model on the CPU
to exercise the worker thread, pause, resume and fine-tuning. The app itself never
does this.

`lofop-studio --self-test report.json` starts the app without a window, probes the GPU,
runs one background worker and writes a JSON report (exit code 0 when everything works).
The Windows build script runs it on the frozen app.

The screenshots in `docs/images` come from the app itself, rendered offscreen.

## Citing

If you use the studio in research, please cite it; [CITATION.cff](CITATION.cff) has the
details (GitHub shows a *Cite this repository* button for it).

```bibtex
@software{lofop_models_generator,
  author  = {Sasikumar, Durgamani},
  title   = {{LOFOP Models Generator}},
  version = {0.4.0},
  year    = {2026},
  url     = {https://github.com/tedo001/lofop-models-generator}
}
```

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE) (bundled OFL fonts).
