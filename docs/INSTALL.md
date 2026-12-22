# Installing LOFOP Models Generator

The studio is a Python package (`lofop-models-generator`, import name `lmg`) with two
commands: `lofop-studio` (the window) and `lofop-models-generator` (the same entry point
with a console, useful for `--self-test`).

## Linux: tested clean install

These are the exact commands of a clean install that was run and checked on
16 December 2026 (Linux x86-64, no GPU, nothing preinstalled in the environment):

```bash
git clone --branch main https://github.com/tedo001/lofop-models-generator
cd lofop-models-generator
python3 -m venv venv
. venv/bin/activate
python -m pip install --upgrade pip
python -m pip install .
QT_QPA_PLATFORM=offscreen lofop-studio --self-test self-test.json   # exit code 0
python -m pip install ".[dev]"
QT_QPA_PLATFORM=offscreen python -m pytest
```

| Step | Result |
|---|---|
| `pip install .` (Python 3.13.18) | finished in 3 min; it pulled `lofop 1.3.2`, `torch 2.15.0` (the CUDA build from PyPI), `PySide6 6.12.1`, `pyqtgraph 0.14.0`, `numpy 2.5.5`, `onnxruntime 1.32.0`; the environment takes 6.9 GB, almost all of it PyTorch and its CUDA libraries |
| `lofop-studio --self-test` | exit code 0: all five workspaces built, the GPU probe reported no CUDA GPU (training disabled, as designed), a worker process started and imported PyTorch and LOFOP |
| `pytest` | 158 passed |

On a machine without an NVIDIA GPU, install the CPU build of PyTorch first. It is much
smaller, and everything except training works:

```bash
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install .
```

For training, install a CUDA build of PyTorch that matches your driver (for example
`--index-url https://download.pytorch.org/whl/cu126`), then the studio.

Optional exporters: `python -m pip install ".[export]"` adds OpenVINO and LiteRT
(`ai-edge-torch`).

## Minimum versions

`pyproject.toml` declares the oldest versions the studio supports. They were checked by
installing exactly those versions (`uv pip install --resolution lowest-direct ".[dev]"`)
on Python 3.10.20 and running the self-test and the full test suite:

| Package | Minimum | Note |
|---|---|---|
| Python | 3.10 | |
| `lofop` | 1.3.2 | 1.3.1 lacks the output comparison the export parity gate uses: exporting failed with an `ImportError`, so the floor was raised from 1.3.1 |
| `PySide6` | 6.8 | with 6.6 the self-test and every other test passed, but `QTest.wheelEvent`, which the scrolling tests need to send real wheel events, first appears in 6.8, so the floor was raised from 6.6 to keep every behaviour tested |
| `pyqtgraph` | 0.13.3 | |
| `numpy` | 1.24 | |
| `opencv-python` | 4.8 | |
| `Pillow` | 10.0 | |
| `huggingface_hub` | 0.24 | declared floor; current releases of LOFOP's dependencies require 1.31 or newer, so 1.31.0 is the oldest version that actually installed |

Other versions in the minimum-version run were `torch 2.14.1` and `onnxruntime 1.23.2`
(LOFOP's own floors decide these). With the floors above, the run gave
**157 passed, 1 skipped**. The skipped test reads `pyproject.toml` with `tomllib`, which
Python 3.10 does not have.

The continuous-integration workflow ([.github/workflows/tests.yml](../.github/workflows/tests.yml))
repeats the newest-version install on Python 3.10 and 3.12 on every push.

## Windows

Two routes, both described in their own guides:

- **Installer** (no Python needed): download `LOFOP-Models-Generator-v<version>-win64-setup.exe`
  from the [GitHub Releases](https://github.com/tedo001/lofop-models-generator/releases)
  page, or build it with [BUILD_WINDOWS.md](BUILD_WINDOWS.md).
- **From source:** `. .\scripts\setup_venv_gpu.ps1` in PowerShell creates `venv_gpu`
  with CUDA PyTorch, LOFOP and the studio; see [WINDOWS_SETUP.md](WINDOWS_SETUP.md).

The Windows release workflow runs `--self-test` on the frozen app before it publishes an
installer. A clean from-source install on Windows has not been repeated for this
document.

## Checking an install

```bash
lofop-models-generator --self-test report.json
```

This builds the window without showing it, probes the GPU, starts one background worker
that imports PyTorch and LOFOP, and writes what it found to `report.json`. Exit code 0
means the install works; the `gpu` entry says whether training is available.
