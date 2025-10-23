from __future__ import annotations
import logging

import argparse
import ast
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple


def scan_py(path: Path) -> Dict[str, Any]:
	text = path.read_text(encoding="utf-8", errors="ignore")
	try:
		tree = ast.parse(text, filename=str(path))
		defs: List[Dict[str, Any]] = []
		for node in ast.walk(tree):
			if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
				defs.append({
					"name": node.name,
					"kind": node.__class__.__name__,
					"lineno": getattr(node, "lineno", None),
				})
		return {"file": str(path), "defs": defs}
	except SyntaxError as e:
		# Record parse errors but do not fail the entire index build
		return {"file": str(path), "error": f"SyntaxError: {e}"}


def build_index(root: Path) -> Dict[str, Any]:
	entries: List[Dict[str, Any]] = []
	for p in root.rglob("*.py"):
		if "/.venv/" in str(p):
			continue
		entries.append(scan_py(p))
	# Attach richer code graph for downstream tools
	graph = index_python_repo(root)
	return {"root": str(root), "entries": entries, "graph": graph}


def _extract_imports_and_calls(tree: ast.AST) -> Tuple[List[str], List[str]]:
    imports: List[str] = []
    calls: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for n in node.names:
                imports.append(n.name)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            for n in node.names:
                name = f"{mod}.{n.name}" if mod else n.name
                imports.append(name)
        elif isinstance(node, ast.Call):
            fn = node.func
            name = None
            if isinstance(fn, ast.Name):
                name = fn.id
            elif isinstance(fn, ast.Attribute):
                # attempt to reconstruct dotted attr
                parts: List[str] = []
                cur: Any = fn
                while isinstance(cur, ast.Attribute):
                    parts.append(cur.attr)
                    cur = cur.value
                if isinstance(cur, ast.Name):
                    parts.append(cur.id)
                parts.reverse()
                name = ".".join(parts)
            if name:
                calls.append(name)
    return imports, calls


def index_python_repo(root: str | Path) -> Dict[str, Dict[str, List[Dict[str, Any]]]]:
	"""Build a lightweight symbol index compatible with planner expectations.

	Returns a dict with keys: functions, classes, calls; each maps absolute file paths
	to lists of objects (at minimum, with a name field).
	"""
	root_path = Path(root).resolve()
	functions: Dict[str, List[Dict[str, Any]]] = {}
	classes: Dict[str, List[Dict[str, Any]]] = {}
	calls: Dict[str, List[Dict[str, Any]]] = {}
	imports_map: Dict[str, List[str]] = {}
	for p in root_path.rglob("*.py"):
		if "/.venv/" in str(p):
			continue
		try:
			text = p.read_text(encoding="utf-8", errors="ignore")
			try:
				tree = ast.parse(text, filename=str(p))
			except SyntaxError:
				continue
			f_list: List[Dict[str, Any]] = []
			c_list: List[Dict[str, Any]] = []
			for node in ast.walk(tree):
				if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
					f_list.append({"name": node.name, "lineno": getattr(node, "lineno", None)})
				elif isinstance(node, ast.ClassDef):
					c_list.append({"name": node.name, "lineno": getattr(node, "lineno", None)})
			abs_path = str(p.resolve())
			if f_list:
				functions[abs_path] = f_list
			if c_list:
				classes[abs_path] = c_list
			imps, call_names = _extract_imports_and_calls(tree)
			if call_names:
				calls[abs_path] = [{"name": n} for n in call_names]
			else:
				calls.setdefault(abs_path, [])
			if imps:
				imports_map[abs_path] = imps
		except Exception:
			continue
	return {"functions": functions, "classes": classes, "calls": calls, "imports": imports_map}


def main(argv: List[str] | None = None) -> int:
	parser = argparse.ArgumentParser(description="Build a simple code index")
	parser.add_argument("--root", default="/data/agiattempt/agi_dw", help="Root to index")
	parser.add_argument("--out", default="/data/agiattempt/agi_dw/data/sandbox/tmp/index.json", help="Where to write index JSON")
	args = parser.parse_args(argv)
	idx = build_index(Path(args.root))
	out = Path(args.out)
	out.parent.mkdir(parents=True, exist_ok=True)
	out.write_text(json.dumps(idx, ensure_ascii=False, indent=2), encoding="utf-8")
	print(str(out))
	return 0


if __name__ == "__main__":
	raise SystemExit(main())