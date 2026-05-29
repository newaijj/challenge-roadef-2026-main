#!/usr/bin/env python3
"""Format checker JSON output into a human-readable summary."""

from __future__ import annotations

import argparse
import json
import re
import sys
from typing import Any


def parse_checker_output(text: str) -> Any:
    text = text.strip()
    if not text:
        raise ValueError("No checker output provided")

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}\s*$", text, re.DOTALL)
        if not match:
            raise
        return json.loads(match.group(0))


def format_objectives(objectives: list[dict[str, Any]]) -> str:
    if not objectives:
        return "No objectives present."

    lines = ["Objectives:"]
    headers = ["t", "mlu", "inv_load_cost", "jain_index"]
    widths = [
        max(
            max(len(str(item.get(key, ""))) for item in objectives),
            len(key),
        )
        for key in headers
    ]
    row = "  " + "  ".join(key.ljust(width) for key, width in zip(headers, widths))
    lines.append(row)
    lines.append("  " + "  ".join("-" * width for width in widths))

    for obj in objectives:
        row = "  " + "  ".join(
            f"{obj.get(key, "")!s}".ljust(width) for key, width in zip(headers, widths)
        )
        lines.append(row)

    return "\n".join(lines)


def format_saturations(saturations: list[dict[str, Any]], limit: int = 20) -> str:
    if not saturations:
        return "No saturations present."

    sorted_sat = sorted(saturations, key=lambda item: float(item.get("sat", 0)), reverse=True)
    lines = [f"Top {min(limit, len(sorted_sat))} saturations:"]
    lines.append("  t   from   to   sat")
    lines.append("  ---  ----  ----  -------")

    for entry in sorted_sat[:limit]:
        t = entry.get("t", "")
        src = entry.get("from", "")
        dst = entry.get("to", "")
        sat = entry.get("sat", "")
        lines.append(f"  {str(t):<3}  {str(src):<4}  {str(dst):<4}  {sat}")

    if len(sorted_sat) > limit:
        lines.append(f"  ... plus {len(sorted_sat) - limit} more entries")

    return "\n".join(lines)


def format_summary(data: dict[str, Any], top_saturations: int = 20) -> str:
    sections = []

    valid = data.get("valid")
    if valid is not None:
        sections.append(f"Valid: {valid}")

    if "total_cost" in data:
        sections.append(f"Total cost: {data['total_cost']}")
    if "total_srpaths" in data:
        sections.append(f"Total SR paths: {data['total_srpaths']}")
    if "total_segments" in data:
        sections.append(f"Total segments: {data['total_segments']}")

    if sections:
        output = ["Checker summary:", *sections]
    else:
        output = ["Checker summary: (no top-level summary fields present)"]

    objectives = data.get("objectives", [])
    output.append("")
    output.append(format_objectives(objectives))

    saturations = data.get("saturations", [])
    output.append("")
    output.append(format_saturations(saturations, limit=top_saturations))

    if "valid" in data and not data["valid"]:
        output.append("")
        output.append("Warning: the checker report indicates an invalid solution.")

    return "\n".join(output)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Format JSON output from the ROADEF checker into a readable summary."
    )
    parser.add_argument(
        "input",
        nargs="?",
        help="Path to a checker JSON output file. If omitted, reads from stdin.",
    )
    parser.add_argument(
        "--top-saturations",
        type=int,
        default=20,
        help="Number of saturation entries to show (default: 20).",
    )
    parser.add_argument(
        "--raw",
        action="store_true",
        help="Print the parsed JSON object with indentation instead of formatted output.",
    )
    args = parser.parse_args()

    try:
        if args.input:
            with open(args.input, "r", encoding="utf-8") as handle:
                text = handle.read()
        else:
            text = sys.stdin.read()

        data = parse_checker_output(text)

        if args.raw:
            print(json.dumps(data, indent=2, ensure_ascii=False))
            return 0

        if not isinstance(data, dict):
            print("Checker output is not a JSON object. Showing raw JSON:")
            print(json.dumps(data, indent=2, ensure_ascii=False))
            return 0

        print(format_summary(data, top_saturations=args.top_saturations))
        return 0

    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
