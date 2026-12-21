"""Regenerate every number in Section 3 of the paper, from the repository root:

    python -m experiments.reproduce            # the full CPU run (hours)
    python -m experiments.reproduce --quick    # minutes: checks the pipeline only
    python -m experiments.reproduce --only e5_nms,summary

Each stage runs one script of this folder in its own process and writes raw
JSON to ``experiments/results/`` (``--quick`` writes to ``results/quick/``
with tiny settings, so it never overwrites published results). Stages that
are already complete are cached by the scripts themselves; ``--fresh``
removes the stage's results first. ``reproduce_log.json`` records every
stage's command, settings, exit code and duration, and the code version.
The last stage, ``summary``, writes ``section3.json``: the numbers the paper
quotes, each with the result file it was read from.

The GPU part (training on CUDA, a T4) is a Colab notebook:
``experiments/colab/reproduce_gpu_colab.ipynb``.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

#: name -> (script and arguments, result files or folders it writes, extra settings)
STAGES: dict[str, tuple[list[str], list[str], dict[str, str]]] = {
    "e2_studio_workflow": (["e2_studio_workflow.py"], ["e2"], {}),
    "e2_footprint": (["e2_footprint.py"], ["e2_footprint.json"], {}),
    "e3_export_runtime": (["e3_export_runtime.py"], ["e3_export_runtime.json"], {}),
    "e6_dashboard_benchmark": (["e6_dashboard_benchmark.py"], ["e6_dashboard_benchmark.json"],
                               {}),
    "e4_loader": (["e4_loader.py"], ["e4_loader.json"], {}),
    "e5_nms": (["e5_nms.py"], ["e5_nms.json"], {}),
    "e1_coco_zoo": (["e1_coco_zoo.py"], ["e1_coco_zoo.json"], {}),
    "e1b_latency": (["e1b_latency.py"], [], {}),
    "quality": (["quality.py"], ["quality.json"], {}),
}
ORDER = [*STAGES, "summary"]

#: Settings that make every stage finish in minutes (pipeline check, not results).
QUICK = {"E1_LIMIT": "20", "E1_MODELS": "dfine-n", "E2_EPOCHS": "1", "E2_TEACHER_EPOCHS": "1",
         "E2_FT_EPOCHS": "1", "E2_SEEDS": "0", "E5_SIZES": "100,1000", "E5_RUNS": "5"}


def git_state() -> dict:
    def run(*args: str) -> str:
        try:
            return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True,
                                  check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return ""
    return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain"))}


def versions() -> dict:
    out = {"python": sys.version.split()[0]}
    for name in ("lmg", "lofop", "torch", "torchvision", "onnxruntime", "openvino", "numpy"):
        try:
            module = __import__(name)
            out[name] = getattr(module, "__version__", "?")
        except ImportError:
            out[name] = None
    return out


def summary(results: Path) -> dict:
    """The numbers Section 3 quotes, each with the file it came from."""

    def load(name: str):
        path = results / name
        return json.loads(path.read_text()) if path.is_file() else None

    def mean_sd(values: list[float]) -> dict:
        import statistics

        return {"mean": statistics.fmean(values),
                "sd": statistics.stdev(values) if len(values) > 1 else 0.0, "n": len(values)}

    out: dict = {"sources": {}}
    e1 = load("e1_coco_zoo.json")
    if e1:
        out["sources"]["e1"] = "e1_coco_zoo.json"
        out["e1"] = {"images": e1["subset_images"], "boxes": e1["subset_boxes"], "models": {
            name: {k: row.get(k) for k in ("map50_95", "map50", "params", "gflops", "cpu_fps")}
            | {"pycocotools_map50_95": row["pycoco"]["stats"][0]}
            for name, row in e1["models"].items()}}
    e2 = results / "e2"
    if (e2 / "splits.json").is_file():
        out["sources"]["e2"] = "e2/*.json"
        seeds = sorted(int(p.stem.removeprefix("student_seed").removesuffix("_test"))
                       for p in e2.glob("student_seed*_test.json"))
        arms = {}
        for arm in ("student", "kd", "ft_hard", "ft_random", "ft_all"):
            values = [load(f"e2/{arm}_seed{s}_test.json") for s in seeds]
            values = [v for v in values if v]
            if values:
                arms[arm] = {k: mean_sd([v[k] for v in values])
                             for k in ("map50_95", "map50")}
        teacher = load("e2/teacher_test.json")
        selected = [load(f"e2/ft_hard_seed{s}.json") for s in seeds]
        out["e2"] = {"splits": load("e2/splits.json"), "seeds": seeds, "test": arms,
                     "teacher_test": teacher,
                     "hard_selected": [s["selected"] for s in selected if s]}
    e3 = load("e3_export_runtime.json")
    if e3:
        out["sources"]["e3"] = "e3_export_runtime.json"
        out["e3"] = {label: {
            "exports": {fmt: {k: v.get(k) for k in ("seconds", "mb")}
                        | ({"parity": v["parity"]["summary"], "parity_passed":
                            v["parity"]["passed"]} if "parity" in v else {})
                        | ({"error": v["error"]} if "error" in v else {})
                        for fmt, v in row["exports"].items()},
            "accuracy": row["accuracy"],
            "latency_ms": {k: v["median_ms"] for k, v in row["latency"].items()}}
            for label, row in e3["models"].items()}
    e6 = load("e6_dashboard_benchmark.json")
    if e6:
        out["sources"]["e6"] = "e6_dashboard_benchmark.json"
        out["e6"] = {key: {k: row.get(k) for k in ("parameters", "flops", "gpu_fps", "cpu_fps",
                                                   "size_mb", "int8_mb", "map50", "map50_95")}
                     | {"image_size": row["protocol"]["image_size"]}
                     for key, row in e6["rows"].items()}
    e4 = load("e4_loader.json")
    if e4:
        out["sources"]["e4"] = "e4_loader.json"
        out["e4"] = e4
    e5 = load("e5_nms.json")
    if e5:
        out["sources"]["e5"] = "e5_nms.json"
        out["e5"] = [{"boxes": c["boxes"], "iou": c["iou_threshold"],
                      "ms": {k: v["median_ms"] for k, v in c["ms"].items()},
                      "same_boxes": c["same_boxes_as_torchvision"]} for c in e5["cases"]]
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true",
                        help="tiny settings, results in results/quick/ (pipeline check)")
    parser.add_argument("--only", default="", help="comma-separated stages: " + ",".join(ORDER))
    parser.add_argument("--fresh", action="store_true",
                        help="delete the selected stages' results before running them")
    args = parser.parse_args(argv)

    stages = [s for s in args.only.split(",") if s] or ORDER
    unknown = sorted(set(stages) - set(ORDER))
    if unknown:
        parser.error(f"unknown stage(s) {unknown}; choose from {ORDER}")
    results = HERE / "results" / ("quick" if args.quick else "")
    work = Path(os.environ.get("SX_WORK", HERE / "work"))
    env = dict(os.environ, SX_RESULTS=str(results), PYTHONUNBUFFERED="1")
    if args.quick:
        env.update(QUICK)
        quick_work = work / "quick"
        quick_work.mkdir(parents=True, exist_ok=True)
        if (work / "coco").exists() and not (quick_work / "coco").exists():
            (quick_work / "coco").symlink_to((work / "coco").resolve())
        env["SX_WORK"] = str(quick_work)
    results.mkdir(parents=True, exist_ok=True)
    logs = Path(env.get("SX_WORK", work)) / "logs"
    logs.mkdir(parents=True, exist_ok=True)

    log_path = results / "reproduce_log.json"
    log = json.loads(log_path.read_text()) if log_path.is_file() else {"stages": {}}
    # Top-level git and versions describe the latest invocation; each stage keeps
    # the commit it ran at, so a later ``--only`` run does not hide an earlier one.
    log.update(git=git_state(), versions=versions(), quick=args.quick,
               settings={k: env[k] for k in sorted(QUICK) if k in env})
    failed = []
    for stage in [s for s in ORDER if s in stages]:
        start = time.time()
        if stage == "summary":
            (results / "section3.json").write_text(json.dumps(summary(results), indent=1))
            log["stages"][stage] = {"exit": 0, "seconds": time.time() - start,
                                    "wrote": "section3.json"}
            print("summary -> section3.json", flush=True)
            continue
        script, outputs, extra = STAGES[stage]
        if args.fresh:
            for name in outputs:
                target = results / name
                if target.is_dir():
                    shutil.rmtree(target)
                elif target.exists():
                    target.unlink()
        command = [sys.executable, *script]
        print(f"== {stage}: {' '.join(script)}", flush=True)
        with open(logs / f"{stage}.log", "w") as stream:
            code = subprocess.run(command, cwd=HERE, env={**env, **extra}, stdout=stream,
                                  stderr=subprocess.STDOUT).returncode
        log["stages"][stage] = {"command": " ".join(["python", *script]), "exit": code,
                                "git": git_state(),
                                "seconds": time.time() - start, "log": str(logs / f"{stage}.log"),
                                "finished": time.strftime("%Y-%m-%dT%H:%M:%S")}
        log_path.write_text(json.dumps(log, indent=1))
        print(f"   exit {code} after {time.time() - start:.0f} s", flush=True)
        if code:
            failed.append(stage)
    log_path.write_text(json.dumps(log, indent=1))
    if failed:
        print("FAILED:", ", ".join(failed), file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
