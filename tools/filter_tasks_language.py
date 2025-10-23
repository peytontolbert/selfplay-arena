#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict


def _is_english(text: str) -> bool:
    if not text:
        return False
    ascii_letters = 0
    ascii_printable = 0
    total = 0
    cjk = 0
    for ch in text:
        total += 1
        code = ord(ch)
        # Basic ASCII printable range
        if 32 <= code <= 126:
            ascii_printable += 1
            if (65 <= code <= 90) or (97 <= code <= 122):
                ascii_letters += 1
        # Detect common CJK and fullwidth ranges
        if (
            0x3040 <= code <= 0x30FF  # Hiragana/Katakana
            or 0x4E00 <= code <= 0x9FFF  # CJK Unified Ideographs
            or 0x3400 <= code <= 0x4DBF  # CJK Ext A
            or 0xAC00 <= code <= 0xD7AF  # Hangul
            or 0xFF00 <= code <= 0xFFEF  # Fullwidth forms
        ):
            cjk += 1
    if cjk > 0:
        return False
    # Require some ASCII letters and a high ratio of ASCII printable
    if ascii_letters == 0:
        return False
    ratio = float(ascii_printable) / float(max(1, total))
    return ratio >= 0.6


def filter_english(input_path: str, output_path: str, overwrite: bool = False) -> None:
    inp = Path(input_path)
    outp = Path(output_path)
    if not inp.exists():
        raise SystemExit(f"Input file not found: {inp}")
    if outp.exists() and (not overwrite):
        raise SystemExit(f"Output file exists: {outp} (use --overwrite to replace)")
    outp.parent.mkdir(parents=True, exist_ok=True)

    kept = 0
    total = 0
    with inp.open("r", encoding="utf-8") as f_in, outp.open("w", encoding="utf-8") as f_out:
        for ln in f_in:
            total += 1
            ln = ln.strip()
            if not ln:
                continue
            try:
                obj: Dict[str, Any] = json.loads(ln)
            except Exception:
                continue
            desc = str(obj.get("description", "") or "")
            # Fallback to name if description missing
            txt = desc if desc.strip() else str(obj.get("name", ""))
            if _is_english(txt):
                f_out.write(json.dumps(obj, ensure_ascii=False) + "\n")
                kept += 1
    print(f"kept={kept} total={total}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Filter tasks to English-only descriptions")
    ap.add_argument("--input", required=True, help="Path to enriched tasks.jsonl")
    ap.add_argument("--output", required=True, help="Path for filtered English-only tasks.jsonl")
    ap.add_argument("--overwrite", action="store_true", help="Allow overwriting the output file")
    args = ap.parse_args()
    filter_english(args.input, args.output, overwrite=bool(args.overwrite))


if __name__ == "__main__":
    main()


