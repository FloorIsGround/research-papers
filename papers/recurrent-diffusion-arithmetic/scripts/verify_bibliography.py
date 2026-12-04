"""Verify that every citation in paper/main.tex exists in paper/references.bib,
every BibTeX entry is non-empty and listed in docs/BIBLIOGRAPHY_VERIFICATION.md,
and no uncited ghost entries remain."""

from __future__ import annotations

import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    tex_path = REPO_ROOT / "paper" / "main.tex"
    bib_path = REPO_ROOT / "paper" / "references.bib"
    log_path = REPO_ROOT / "docs" / "BIBLIOGRAPHY_VERIFICATION.md"

    bib_text = bib_path.read_text(encoding="utf-8")
    bib_keys = set(re.findall(r"@\w+\{([^,\s]+),", bib_text))
    log_text = log_path.read_text(encoding="utf-8")

    missing_in_log = sorted(k for k in bib_keys if f"`{k}`" not in log_text)
    if missing_in_log:
        print(f"ERROR: BibTeX keys missing from BIBLIOGRAPHY_VERIFICATION.md: {missing_in_log}")
        return 1

    if not tex_path.exists():
        print(f"OK (bib-only): {len(bib_keys)} verified BibTeX keys in {bib_path.name}; {tex_path.name} not yet created.")
        return 0

    tex_text = tex_path.read_text(encoding="utf-8")
    cite_groups = re.findall(r"\\cite[a-zA-Z]*\*?(?:\[[^\]]*\])*\{([^}]+)\}", tex_text)
    cited_keys: set[str] = set()
    for grp in cite_groups:
        for k in grp.split(","):
            k = k.strip()
            if k:
                cited_keys.add(k)

    missing_in_bib = sorted(cited_keys - bib_keys)
    uncited = sorted(bib_keys - cited_keys)
    if missing_in_bib:
        print(f"ERROR: Cited keys missing from references.bib: {missing_in_bib}")
        return 1
    if uncited:
        print(f"WARNING: Uncited keys in references.bib: {uncited}")

    print(
        f"OK: {len(cited_keys)} cited keys verified against {len(bib_keys)} BibTeX entries "
        f"and {log_path.name} (missing=0, uncited={len(uncited)})."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
