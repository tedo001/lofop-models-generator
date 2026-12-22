"""Script the studio without its window: name a run, export a model, check parity.

Runs on a CPU in under a minute and needs no dataset or download; the
continuous-integration workflow runs it on every push, so the snippet in the
paper and the README cannot drift from the code.

    python examples/scripting_api.py [output-dir]
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import torch
from lofop import LOFOP

from lmg import naming, parity
from lmg.tasks import export_model


def main(out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    # 1. A run name in the studio's one convention: <variant>-DD-MM-YYYY.
    run = naming.run_name("lofop-n", out / "runs")
    assert naming.is_run_name(run), run

    # 2. A small untrained LOFOP model stands in for a trained checkpoint.
    torch.manual_seed(0)
    checkpoint = out / "runs" / run / "best.pt"
    checkpoint.parent.mkdir(parents=True)
    LOFOP("lofop-n", device="cpu", image_size=64, class_names=["circle", "square"]).save(checkpoint)

    # 3. Export to ONNX: the same call the Export & Publish workspace makes.
    #    The parity gate runs inside it and fails the export when it fails.
    onnx = export_model(str(checkpoint), fmt="onnx", out=out / "model.onnx", fuse=True,
                        half=False, dynamic=False, device="cpu", data=None,
                        progress=print, parity=True, parity_images=4)

    # 4. The gate's report travels next to the exported file.
    report = json.loads(Path(f"{onnx}.parity.json").read_text())
    print(parity.ParityReport(**report).summary())
    assert report["passed"] is True
    return report


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(tempfile.mkdtemp())
    main(target)
