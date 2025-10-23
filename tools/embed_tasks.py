#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


# ---------------- Canonicalization ---------------- #


def _load_catalog(path: Optional[str]) -> List[Dict[str, Any]]:
    if not path:
        return []
    p = Path(path)
    if not p.exists():
        return []
    items: List[Dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            try:
                obj = json.loads(ln)
                if isinstance(obj, dict):
                    items.append(obj)
            except Exception:
                continue
    return items


def _load_foundry_templates() -> List[Any]:
    try:
        from modules.tasks_foundry import _REGISTRY
        return list(_REGISTRY)
    except Exception:
        return []


def _canon_text_for_catalog(obj: Dict[str, Any]) -> str:
    parts: List[str] = []
    for k in ("id", "name", "signature", "description"):
        v = obj.get(k)
        if v:
            parts.append(str(v))
    for k in ("tags", "domain_path", "prohibitions", "requirements", "metamorphics"):
        v = obj.get(k)
        if isinstance(v, list) and v:
            parts.append(" ".join(str(x) for x in v))
    return "\n".join(parts)


def _canon_text_for_template(t: Any) -> str:
    parts: List[str] = []
    name = getattr(t, "name", None)
    sig = getattr(t, "signature", None)
    desc = getattr(t, "description", None)
    for v in (name, sig, desc):
        if v:
            parts.append(str(v))
    for attr in ("tags", "domain_path", "prohibitions", "requirements"):
        v = getattr(t, attr, None)
        if isinstance(v, list) and v:
            parts.append(" ".join(str(x) for x in v))
    return "\n".join(parts)


@dataclass
class Item:
    key: str
    group: str  # "catalog" or "foundry"
    text: str
    meta: Dict[str, Any]


def collect_items(catalog_path: Optional[str], include_foundry: bool) -> List[Item]:
    items: List[Item] = []
    for obj in _load_catalog(catalog_path):
        key = str(obj.get("id") or obj.get("name") or obj.get("short_id") or "")
        if not key:
            continue
        items.append(
            Item(
                key=key,
                group="catalog",
                text=_canon_text_for_catalog(obj),
                meta={
                    "name": obj.get("name"),
                    "signature": obj.get("signature"),
                    "tags": obj.get("tags", []),
                    "domain_path": obj.get("domain_path", []),
                    "difficulty": obj.get("difficulty", 0),
                },
            )
        )
    if include_foundry:
        for t in _load_foundry_templates():
            key = str(getattr(t, "task_id", None) or getattr(t, "name", ""))
            if not key:
                continue
            items.append(
                Item(
                    key=key,
                    group="foundry",
                    text=_canon_text_for_template(t),
                    meta={
                        "name": getattr(t, "name", None),
                        "signature": getattr(t, "signature", None),
                        "tags": list(getattr(t, "tags", []) or []),
                        "domain_path": list(getattr(t, "domain_path", []) or []),
                        "difficulty": int(getattr(t, "difficulty", 0)),
                    },
                )
            )
    return items


# ---------------- Embedding backends ---------------- #


def _embed_sentence_transformers(texts: List[str], model_name: str) -> Optional[List[List[float]]]:
    try:
        from sentence_transformers import SentenceTransformer  # type: ignore
        model = SentenceTransformer(model_name)
        vecs = model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
        return [[float(x) for x in row] for row in vecs]
    except Exception:
        return None


def _embed_tfidf(texts: List[str]) -> Optional[List[List[float]]]:
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer  # type: ignore
        from sklearn.preprocessing import normalize  # type: ignore
        vec = TfidfVectorizer(max_features=8192, ngram_range=(1, 2), min_df=1)
        X = vec.fit_transform(texts)
        X = normalize(X, norm="l2")
        mat: List[List[float]] = []
        for i in range(X.shape[0]):  # type: ignore[attr-defined]
            row = X.getrow(i)
            # Dense conversion can be expensive; keep reasonably small feature cap
            mat.append([float(x) for x in row.toarray().ravel().tolist()])
        return mat
    except Exception:
        return None


def _tokenize(s: str) -> List[str]:
    s = s.lower()
    toks = re.findall(r"[a-z0-9_]+", s)
    return toks


def _embed_simple_bow(texts: List[str]) -> List[List[float]]:
    vocab: Dict[str, int] = {}
    rows: List[List[Tuple[int, float]]] = []
    for s in texts:
        toks = _tokenize(s)
        cnt: Dict[str, int] = {}
        for t in toks:
            cnt[t] = cnt.get(t, 0) + 1
        row: List[Tuple[int, float]] = []
        for t, c in cnt.items():
            if t not in vocab:
                vocab[t] = len(vocab)
            row.append((vocab[t], float(c)))
        rows.append(row)
    dim = len(vocab)
    mat: List[List[float]] = []
    for row in rows:
        v = [0.0] * dim
        for j, w in row:
            v[j] = w
        # l2 normalize
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        mat.append([x / n for x in v])
    return mat


def embed_texts(texts: List[str], prefer: str = "auto") -> List[List[float]]:
    if prefer == "auto":
        prefer = os.environ.get("SELFPLAY_EMBED_BACKEND", "auto").strip() or "auto"
    # Try ST first if requested or auto
    if prefer in ("auto", "st", "sentence"):
        name = os.environ.get("SELFPLAY_EMBED_MODEL", "intfloat/e5-base-v2")
        vecs = _embed_sentence_transformers(texts, name)
        if vecs is not None:
            return vecs
        if prefer in ("st", "sentence"):
            return _embed_simple_bow(texts)
    # Try TF-IDF next
    if prefer in ("auto", "tfidf"):
        vecs = _embed_tfidf(texts)
        if vecs is not None:
            return vecs
        if prefer == "tfidf":
            return _embed_simple_bow(texts)
    # Fallback
    return _embed_simple_bow(texts)


# ---------------- Clustering ---------------- #


def _cluster_kmeans(X: List[List[float]], min_k: int = 8, max_k: int = 64) -> List[int]:
    try:
        from sklearn.cluster import KMeans  # type: ignore
        from sklearn.metrics import silhouette_score  # type: ignore
        best_labels: Optional[List[int]] = None
        best_score = -1.0
        n = len(X)
        if n <= min_k:
            return list(range(n))
        # Try a small set of k's
        ks = sorted(set([min_k, max(min_k + 1, n // 20), max(min_k + 2, n // 10), max_k]))
        for k in ks:
            k = max(2, min(k, n - 1))
            km = KMeans(n_clusters=k, n_init=5, random_state=42)
            labels = km.fit_predict(X)
            try:
                sc = float(silhouette_score(X, labels))
            except Exception:
                sc = -1.0
            if sc > best_score:
                best_score = sc
                best_labels = list(map(int, labels))
        if best_labels is None:
            return [0 for _ in X]
        return best_labels
    except Exception:
        # Simple threshold clustering by cosine similarity
        def dot(a: List[float], b: List[float]) -> float:
            m = min(len(a), len(b))
            return sum(a[i] * b[i] for i in range(m))

        labels: List[int] = [-1] * len(X)
        centers: List[List[float]] = []
        thr = 0.75
        for i, v in enumerate(X):
            best, best_idx = -1.0, -1
            for j, c in enumerate(centers):
                s = dot(v, c)
                if s > best:
                    best, best_idx = s, j
            if best >= thr and best_idx >= 0:
                labels[i] = best_idx
            else:
                labels[i] = len(centers)
                centers.append(v)
        return labels


def _cosine(a: List[float], b: List[float]) -> float:
    m = min(len(a), len(b))
    if m == 0:
        return 0.0
    return sum(a[i] * b[i] for i in range(m))


def compute_coverage(
    items: List[Item],
    labels: List[int],
    vecs: List[List[float]],
    progress_path: Optional[str] = None,
) -> Dict[str, Any]:
    # Aggregate by cluster
    clusters: Dict[int, Dict[str, Any]] = {}
    for idx, (it, c) in enumerate(zip(items, labels)):
        d = clusters.setdefault(c, {"indices": [], "task_keys": [], "groups": set(), "difficulty": []})
        d["indices"].append(idx)
        d["task_keys"].append(it.key)
        d["groups"].add(it.group)
        try:
            d["difficulty"].append(int(it.meta.get("difficulty", 0)))
        except Exception:
            pass
    # Convert groups to list
    for c, d in clusters.items():
        d["groups"] = sorted(list(d.get("groups") or []))  # type: ignore[assignment]
        d["size"] = int(len(d.get("indices", [])))
        if d.get("difficulty"):
            xs = [int(x) for x in d["difficulty"]]
            d["difficulty_mean"] = sum(xs) / float(len(xs))
    # Optional failure stats from progress
    per_task_stats: Dict[str, Dict[str, int]] = {}
    if progress_path:
        try:
            with open(progress_path, "r", encoding="utf-8") as f:
                for ln in f:
                    try:
                        ev = json.loads(ln)
                    except Exception:
                        continue
                    if ev.get("mode") == "arena":
                        spec = ev.get("spec") or {}
                        key = str(spec.get("task_id") or spec.get("name") or "")
                        if not key:
                            continue
                        rep = ev.get("rep") or {}
                        p = int((rep.get("passed") or 0) or 0)
                        t = int((rep.get("total") or 0) or 0)
                        d = per_task_stats.setdefault(key, {"pass": 0, "total": 0})
                        d["pass"] += p; d["total"] += t
        except Exception:
            pass
    # Derive weights: inverse density and failure emphasis
    weights: Dict[str, float] = {}
    cluster_sizes = {c: max(1, int(d.get("size", 1))) for c, d in clusters.items()}
    for c, d in clusters.items():
        sz = float(cluster_sizes[c])
        base_w = 1.0 / math.sqrt(sz)
        for idx in d["indices"]:
            key = items[idx].key
            stat = per_task_stats.get(key)
            fail_w = 1.0
            if stat and stat.get("total", 0) > 0:
                pr = float(stat.get("pass", 0)) / float(max(1, stat.get("total", 0)))
                fail_w = max(1.0, 1.5 - pr)
            weights[key] = float(base_w * fail_w)
    # Normalize weights to mean 1
    if weights:
        mean_w = sum(weights.values()) / float(len(weights))
        if mean_w > 0:
            for k in list(weights.keys()):
                weights[k] = float(weights[k] / mean_w)

    # Prepare output
    out_clusters: List[Dict[str, Any]] = []
    for c in sorted(clusters.keys()):
        d = clusters[c]
        out_clusters.append(
            {
                "cluster": int(c),
                "size": int(d.get("size", 0)),
                "groups": d.get("groups", []),
                "difficulty_mean": d.get("difficulty_mean"),
                "task_keys": d.get("task_keys", []),
            }
        )
    return {"clusters": out_clusters, "weights": weights}


def main() -> None:
    ap = argparse.ArgumentParser()
    # Default catalog under project-root data/
    default_catalog = str((Path(__file__).resolve().parents[1] / "data" / "tasks.jsonl").resolve())
    ap.add_argument("--catalog", default=default_catalog, help="Path to tasks.jsonl")
    ap.add_argument("--include_foundry", action="store_true", default=True, help="Include foundry templates")
    ap.add_argument("--progress", default=None, help="Optional progress.jsonl to incorporate failure rates")
    ap.add_argument("--out", required=True, help="Output JSON file for coverage and weights")
    ap.add_argument("--backend", default="auto", choices=["auto", "sentence", "st", "tfidf", "bow"], help="Embedding backend")
    args = ap.parse_args()

    items = collect_items(args.catalog, include_foundry=bool(args.include_foundry))
    texts = [it.text for it in items]
    vecs = embed_texts(texts, prefer=str(args.backend))
    labels = _cluster_kmeans(vecs)
    cov = compute_coverage(items, labels, vecs, progress_path=args.progress)
    outp = Path(args.out).resolve()
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(cov, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"ok": True, "items": len(items), "clusters": len(cov.get("clusters", [])), "out": str(outp)}))


if __name__ == "__main__":
    main()


