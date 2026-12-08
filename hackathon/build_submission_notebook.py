"""Build hackathon/spielfeld_submission.ipynb directly from the official template.

Replaces ONLY the feature code block in Section 3 while leaving Sections 1, 2, 4,
and 5 (the automatic validator) 100% untouched for Kaggle submission compliance.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TEMPLATE = ROOT / "soccer-feature-design-template.ipynb"
SRC = ROOT / "run_features.py"
OUT = ROOT / "spielfeld_submission.ipynb"


def main() -> None:
    nb = json.loads(TEMPLATE.read_text(encoding="utf-8"))
    src_text = SRC.read_text(encoding="utf-8")

    # Extract everything from SHARED GEOMETRY & TEMPORAL HELPERS through end of other_features()
    start_marker = "# ================= SHARED GEOMETRY & TEMPORAL HELPERS ================="
    end_marker = "def _process_one("
    s_idx = src_text.index(start_marker)
    e_idx = src_text.index(end_marker)
    feature_code = src_text[s_idx:e_idx].strip()

    # Inject into Section 3 code cell between YOUR FEATURE CODE STARTS/ENDS HERE
    replaced = False
    for cell in nb["cells"]:
        if cell.get("cell_type") != "code":
            continue
        joined = "".join(cell["source"])
        if "YOUR FEATURE CODE STARTS HERE" in joined and "YOUR FEATURE CODE ENDS HERE" in joined:
            pre = joined.split("# ================= YOUR FEATURE CODE STARTS HERE =================")[0]
            post = joined.split("# ================= YOUR FEATURE CODE ENDS HERE =================")[1]
            new_src = (
                pre
                + "# ================= YOUR FEATURE CODE STARTS HERE =================\n\n"
                + feature_code
                + "\n\n# ================= YOUR FEATURE CODE ENDS HERE ================="
                + post
            )
            cell["source"] = [line + "\n" for line in new_src.splitlines()[:-1]] + [new_src.splitlines()[-1]]
            cell["outputs"] = []
            cell["execution_count"] = None
            replaced = True
            break

    assert replaced, "Could not locate Section 3 marker in template notebook"
    OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Built {OUT} cleanly (Sections 1, 2, 4, 5 untouched).")


if __name__ == "__main__":
    main()
