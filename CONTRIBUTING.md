# Contributing

Thank you for helping. Bug reports, fixes and new features are all welcome through
GitHub issues and pull requests.

## Set up

```bash
git clone https://github.com/tedo001/lofop-models-generator
cd lofop-models-generator
python -m venv venv && . venv/bin/activate
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu   # or a CUDA build
python -m pip install -e ".[dev]"
```

## Before you open a pull request

```bash
ruff check .
QT_QPA_PLATFORM=offscreen python -m pytest
python examples/scripting_api.py
```

The [Tests workflow](.github/workflows/tests.yml) runs the same three commands on
Python 3.10 and 3.12; a pull request needs it to pass.

## API reference

The scripting API (`lmg.tasks`, `lmg.parity`, `lmg.naming`, `lmg.catalog`, `lmg.data`)
is documented in its docstrings. Build the HTML reference with

```bash
python -m pip install pdoc
pdoc -o api-docs lmg.tasks lmg.parity lmg.naming lmg.catalog lmg.data
```

The Tests workflow builds the same reference and keeps it as the `api-docs` artifact.

## Conventions

- **Long jobs are plain functions.** Anything that takes time goes in `lmg.tasks` (or a
  module it calls) as a function without Qt imports, taking `progress` as its last
  keyword argument. The UI runs it in a worker process with `ProcessJob`, so Cancel can
  stop it.
- **Training is CUDA only.** Do not add a CPU fallback for training. Tests fake the CUDA
  checks instead (see `tests/conftest.py`).
- **Run names** come from `lmg.naming.run_name`: `<variant>-DD-MM-YYYY`, with `-2`,
  `-3` … on collisions, and `<run>-ft-DD-MM-YYYY` for fine-tunes.
- **Every export goes through the parity gate** (`lmg.parity`). Do not lower a tolerance
  to make an export pass; report the case in an issue instead.
- **Numbers carry their protocol.** A benchmark result records how it was timed; an
  estimate is labelled as one.
- **Teachers are Apache-2.0 only**, students are LOFOP-native, and DEIMv2 and DINOv3-based
  models are never offered. Changes to the teacher list need a source for the weights' licence.
- **Tests.** Each fix comes with a test that fails without it. Never weaken or skip an
  existing test to make a change pass.
- **Style.** `ruff` with line length 100; docstrings say what a function does and what
  it returns.

## Reporting a bug

Please include the output of `lofop-models-generator --self-test report.json` (the
`report.json` file), your operating system, GPU and driver, and the steps that show
the problem.

## Licence

By contributing you agree that your contribution is licensed under the Apache License
2.0, like the rest of the project.
