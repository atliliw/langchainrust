#!/usr/bin/env python3
"""Print one version's release notes from the repository changelog."""

import pathlib
import re
import sys


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: release-notes.py VERSION", file=sys.stderr)
        return 2
    version = sys.argv[1]
    changelog = pathlib.Path(__file__).resolve().parent.parent / "CHANGELOG.md"
    lines = changelog.read_text(encoding="utf-8").splitlines()
    heading = re.compile(r"^## \[" + re.escape(version) + r"\](?:\s|$)")
    starts = [i for i, line in enumerate(lines) if heading.match(line)]
    if len(starts) != 1:
        print(f"expected exactly one changelog section for {version}, found {len(starts)}", file=sys.stderr)
        return 1
    start = starts[0]
    end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith("## ")), len(lines))
    notes = "\n".join(lines[start:end]).strip()
    if not "\n" in notes:
        print(f"changelog section for {version} is empty", file=sys.stderr)
        return 1
    print(notes)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
