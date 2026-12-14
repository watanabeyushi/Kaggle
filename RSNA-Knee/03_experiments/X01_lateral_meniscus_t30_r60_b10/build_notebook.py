"""Build the X01 notebook from B01 + overlay_cell.py."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC_NB = (
    ROOT.parents[1]
    / "02_baseline"
    / "B01_0937_weak_label_dinov2_meniscus"
    / "rsna-knee-0937-weak-label-dinov2-meniscus.ipynb"
)
OVERLAY = ROOT / "overlay_cell.py"
DST_NB = ROOT / "rsna-knee-x01-lateral-meniscus-overlay.ipynb"

INTRO = """# X01 — Lateral Meniscus T30/R60/bag10 overlay

B01 (public 0.937) already replaces **Medial Meniscus** with

`0.30 Transformer + 0.60 Raptor + 0.10 bag`.

The bag CSV also has **Lateral Meniscus**. This notebook is B01 plus the same mix on the lateral column. Other ten labels stay on the 0.936 parent.

## Submit

GPU **T4 x2**, Internet **off**. CLI 1.7 push still lands on P100; set T4 in the Kaggle UI.

Hypothesis: both menisci are weakly recovered from reports, so the bag should help lateral the same way it helped medial.
"""


def main() -> None:
    nb = json.loads(SRC_NB.read_text(encoding="utf-8"))
    for cell in nb["cells"]:
        if cell.get("cell_type") == "code":
            cell["outputs"] = []
            cell["execution_count"] = None

    intro_lines = [line + "\n" for line in INTRO.split("\n")]
    nb["cells"].insert(
        0,
        {"cell_type": "markdown", "metadata": {}, "source": intro_lines},
    )

    overlay = OVERLAY.read_text(encoding="utf-8")
    lines = overlay.splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):
        lines[-1] += "\n"
    overlay_idx = 9
    nb["cells"][overlay_idx]["source"] = lines
    nb["cells"][overlay_idx]["outputs"] = []
    nb["cells"][overlay_idx]["execution_count"] = None

    DST_NB.write_text(json.dumps(nb, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {DST_NB} ({DST_NB.stat().st_size} bytes, {len(nb['cells'])} cells)")


if __name__ == "__main__":
    main()
