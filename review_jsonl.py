#!/usr/bin/env python3
"""Step through a JSONL file one line at a time and choose which lines to keep.

Usage:
    python review_jsonl.py input.jsonl kept.jsonl
    python review_jsonl.py input.jsonl kept.jsonl --start 120   # resume at line 120
    python review_jsonl.py input.jsonl kept.jsonl --append      # add to an existing output

Controls:
    k / y / <Enter>  keep the line (written to the output file)
    n / d            discard the line
    q                quit (everything kept so far is already saved)
"""

import argparse
import json
import sys


def pretty(raw: str) -> str:
    """Pretty-print a JSON line; fall back to the raw text if it isn't valid JSON."""
    try:
        return json.dumps(json.loads(raw), indent=2, ensure_ascii=False)
    except json.JSONDecodeError:
        return f"[invalid JSON] {raw}"


def count_lines(path: str) -> int:
    with open(path, "r", encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactively keep/discard lines of a JSONL file.")
    parser.add_argument("input", help="Path to the input .jsonl file")
    parser.add_argument("output", help="Path to write kept lines to")
    parser.add_argument("--start", type=int, default=1,
                        help="1-based line number to start from (useful for resuming)")
    parser.add_argument("--append", action="store_true",
                        help="Append to the output file instead of overwriting it")
    args = parser.parse_args()

    total = count_lines(args.input)
    kept = skipped = 0
    mode = "a" if args.append or args.start > 1 else "w"

    # ## Remove by ID if in FINAL_SEARCH/matched_wildchat.jsonl
    with open("FINAL_SEARCH/matched_wildchat.jsonl", "r", encoding="utf-8") as f:
        matched_ids = {json.loads(line)["id"] for line in f if line.strip()}

    with open(args.input, "r", encoding="utf-8") as fin, \
         open(args.output, mode, encoding="utf-8") as fout:


        seen = 0  # counts non-empty lines
        for raw in fin:
            raw = raw.rstrip("\n")
            if not raw.strip():
                continue
            seen += 1
            if seen < args.start:
                continue

            if json.loads(raw).get("id") in matched_ids:
                skipped += 1
                continue

            print("\n" + "=" * 70)
            print(f"Line {seen} / {total}   (kept: {kept}, discarded: {skipped})")
            print("=" * 70)
            print(pretty(raw))
            print("-" * 70)

            while True:
                try:
                    choice = input("[k]eep / [n]o / [q]uit > ").strip().lower()
                except (EOFError, KeyboardInterrupt):
                    choice = "q"

                if choice in ("k", "y", ""):
                    fout.write(raw + "\n")
                    fout.flush()  # so nothing is lost if you quit or crash
                    kept += 1
                    break
                elif choice in ("n", "d"):
                    skipped += 1
                    break
                elif choice == "q":
                    print(f"\nStopped at line {seen}. Resume with: --start {seen + 1}")
                    print(f"Kept {kept}, discarded {skipped}. Output: {args.output}")
                    return
                else:
                    print("Please enter k, n, or q.")

    print(f"\nDone. Kept {kept}, discarded {skipped}. Output: {args.output}")


if __name__ == "__main__":
    try:
        main()
    except FileNotFoundError as e:
        sys.exit(f"File not found: {e.filename}")