#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict, Any, Optional


def _env_str(name: str, default: str) -> str:
    v = os.environ.get(name)
    return str(v) if v is not None and str(v).strip() != "" else str(default)


def _summarize_heuristic(item: Dict[str, Any]) -> str:
    name = str(item.get("name", "Task")).strip()
    spec = item.get("spec", {}) if isinstance(item.get("spec"), dict) else {}
    io_mode = str(spec.get("io_mode", "")).strip() or "stdio"
    # Heuristic one-liner
    return f"Solve '{name}' ({io_mode}) by reading input and producing the required output."


def _build_desc_prompt(item: Dict[str, Any]) -> str:
    name = str(item.get("name", "")).strip()
    spec = item.get("spec", {}) if isinstance(item.get("spec"), dict) else {}
    tests = spec.get("tests", []) if isinstance(spec, dict) else []
    sample_io = ""
    try:
        if tests:
            t = tests[0]
            if isinstance(t, dict):
                sin = str(t.get("stdin", "")).strip()
                sout = str(t.get("stdout", "")).strip()
                sin = sin[:500]
                sout = sout[:500]
                sample_io = (
                    "Sample test (truncated):\n"
                    + (f"stdin:\n{sin}\n" if sin else "")
                    + (f"stdout:\n{sout}\n" if sout else "")
                )
    except Exception:
        sample_io = ""
    return (
        "You are assisting with code task curation.\n"
        "Write a single-sentence functional description for the task below,"
        " suitable as semantics for a code-generation prompt.\n"
        "Requirements: concise, imperative voice, no markdown, no quotes.\n\n"
        f"Task name: {name}\n"
        + (sample_io + "\n" if sample_io else "")
        + "Answer:"
    )


def _gen_with_model(prompt: str, *, model_name: str, max_new_tokens: int = 64) -> Optional[str]:
    try:
        # Use shared HF client for consistent loading/caching
        from modules.hf_client import HFClient  # type: ignore
        import torch  # type: ignore

        client = HFClient.get_cached(model_name)
        tok = client.tokenizer
        model = client.model
        enc = tok(prompt, return_tensors="pt")
        enc = {k: v.to(next(model.parameters()).device) for k, v in enc.items()}
        gen = model.generate(
            **enc,
            do_sample=True,
            temperature=0.3,
            top_p=0.9,
            max_new_tokens=int(max_new_tokens),
            eos_token_id=getattr(tok, "eos_token_id", None),
            pad_token_id=getattr(tok, "pad_token_id", getattr(tok, "eos_token_id", None)),
        )
        text = tok.decode(gen[0][enc["input_ids"].shape[1] :], skip_special_tokens=True)
        # Take the first line; strip artifacts
        first = text.strip().splitlines()[0].strip()
        # Avoid markdown/quotes
        first = first.strip().strip("`").strip('"').strip("'")
        return first
    except Exception:
        return None


def _html_to_text(html: str) -> str:
    # Minimal HTML to text with basic structure preservation for headings and pre blocks
    from html.parser import HTMLParser  # type: ignore

    class _Parser(HTMLParser):
        def __init__(self) -> None:
            super().__init__()
            self.parts: list[str] = []
            self.in_pre = False

        def handle_starttag(self, tag: str, attrs):  # type: ignore[override]
            t = tag.lower()
            if t in ("h1", "h2", "h3", "p", "div", "section"):
                self.parts.append("\n")
            elif t == "br":
                self.parts.append("\n")
            elif t == "pre":
                self.in_pre = True
                self.parts.append("\n")

        def handle_endtag(self, tag: str):  # type: ignore[override]
            t = tag.lower()
            if t in ("h1", "h2", "h3", "p", "div", "section", "pre"):
                if t == "pre":
                    self.in_pre = False
                self.parts.append("\n")

        def handle_data(self, data: str):  # type: ignore[override]
            if not data:
                return
            if self.in_pre:
                self.parts.append(data)
            else:
                # Collapse whitespace but keep spaces
                txt = " ".join(str(data).split())
                if txt:
                    self.parts.append(txt + " ")

        def get_text(self) -> str:
            raw = "".join(self.parts)
            # Normalize consecutive blank lines
            lines = [ln.rstrip() for ln in raw.splitlines()]
            # Remove duplicate blank lines
            cleaned: list[str] = []
            for ln in lines:
                if ln.strip() == "" and (cleaned and cleaned[-1].strip() == ""):
                    continue
                cleaned.append(ln)
            return "\n".join(cleaned).strip()

    try:
        p = _Parser()
        p.feed(html or "")
        return p.get_text()
    except Exception:
        # Fallback: strip tags roughly
        try:
            import re as _re
            txt = _re.sub(r"<[^>]+>", " ", html)
            return " ".join(txt.split())
        except Exception:
            return html.strip()


def _read_html_description(item: Dict[str, Any], html_root: Optional[str]) -> Optional[str]:
    # Try to locate and extract full statement from CodeNet problem HTML
    try:
        pid = str(item.get("id", "")).strip()
        if not pid:
            return None
        # Choose root
        root = None
        if html_root and str(html_root).strip():
            root = Path(str(html_root)).resolve()
        else:
            # Attempt to infer from item["source"]["dataset"] path if present
            src = item.get("source") if isinstance(item.get("source"), dict) else {}
            base = (src or {}).get("dataset_root") or (src or {}).get("dataset")
            if isinstance(base, str) and base.strip():
                root = Path(base).resolve()
        if root is None:
            # Fallback to default under project root datasets
            root = (Path(__file__).resolve().parents[1] / "datasets" / "Project_CodeNet").resolve()
        html_path = root / "problem_descriptions" / f"{pid}.html"
        if not html_path.exists():
            return None
        html = html_path.read_text(encoding="utf-8", errors="ignore")
        text = _html_to_text(html)
        return text if text else None
    except Exception:
        return None


def enrich(input_path: str, output_path: str, *, limit: int = 0, use_model: bool = False, overwrite: bool = False, use_html: bool = False, html_root: Optional[str] = None) -> None:
    inp = Path(input_path)
    outp = Path(output_path)
    if not inp.exists():
        raise SystemExit(f"Input file not found: {inp}")
    if outp.exists() and (not overwrite):
        raise SystemExit(f"Output file exists: {outp} (use --overwrite to replace)")
    outp.parent.mkdir(parents=True, exist_ok=True)

    model_name = _env_str("SELFPLAY_MODEL", "meta-llama/Llama-3.1-8B-Instruct")
    wrote = 0
    with inp.open("r", encoding="utf-8") as f_in, outp.open("w", encoding="utf-8") as f_out:
        for ln in f_in:
            try:
                obj = json.loads(ln)
            except Exception:
                continue
            if not isinstance(obj, dict):
                continue
            # Skip if already has description
            if isinstance(obj.get("description"), str) and obj.get("description").strip():
                f_out.write(json.dumps(obj, ensure_ascii=False) + "\n")
                wrote += 1
                if limit > 0 and wrote >= limit:
                    break
                continue
            # Generate/fetch description
            desc = None
            if use_html:
                desc = _read_html_description(obj, html_root)
            if use_model:
                prompt = _build_desc_prompt(obj)
                desc = _gen_with_model(prompt, model_name=model_name)
            if not desc:
                desc = _summarize_heuristic(obj)
            obj["description"] = str(desc).strip()
            f_out.write(json.dumps(obj, ensure_ascii=False) + "\n")
            wrote += 1
            if limit > 0 and wrote >= limit:
                break


def main() -> None:
    ap = argparse.ArgumentParser(description="Enrich CodeNet tasks.jsonl with descriptions (semantics)")
    ap.add_argument("--input", required=True, help="Path to tasks.jsonl")
    ap.add_argument("--output", required=True, help="Path to write enriched tasks.jsonl")
    ap.add_argument("--limit", type=int, default=0, help="Process only first N entries (0=all)")
    ap.add_argument("--use-model", action="store_true", help="Use model to generate descriptions")
    ap.add_argument("--use-html", action="store_true", help="Extract full description from CodeNet HTML when available")
    ap.add_argument("--html-root", default="", help="Project_CodeNet root (defaults to dataset path or /data/.../Project_CodeNet)")
    ap.add_argument("--overwrite", action="store_true", help="Allow overwriting the output file")
    args = ap.parse_args()
    enrich(
        args.input,
        args.output,
        limit=int(args.limit),
        use_model=bool(args.use_model),
        overwrite=bool(args.overwrite),
        use_html=bool(args.use_html),
        html_root=str(args.html_root or "").strip() or None,
    )


if __name__ == "__main__":
    main()


