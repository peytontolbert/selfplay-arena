from __future__ import annotations
import logging

import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np


def _try_imports():
	try:
		import faiss  # type: ignore
	except Exception as e:
		raise RuntimeError("faiss is required. pip install faiss-cpu") from e
	try:
		from sentence_transformers import SentenceTransformer  # type: ignore
	except Exception as e:
		raise RuntimeError("sentence-transformers is required. pip install sentence-transformers") from e
	return faiss, SentenceTransformer


@dataclass
class MemoryItem:
	uid: str
	text: str
	tags: List[str] | None = None
	ts_epoch: float | None = None
	quality: float = 0.5


class EpisodicMemory:
	"""
	SentenceTransformers embeddings + FAISS (inner product) index.
	Cosine similarity via normalized embeddings.
	"""

	def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2", device: str | None = None) -> None:
		faiss, SentenceTransformer = _try_imports()
		self.faiss = faiss
		self.model_name = model_name
		self.model = SentenceTransformer(model_name, device=device)
		self.index = None  # type: ignore[var-annotated]
		self.items: List[MemoryItem] = []

	@staticmethod
	def _row_to_text(obj: Dict[str, Any]) -> Tuple[str, str]:
		uid = str(obj.get("task_id") or obj.get("id") or obj.get("uid") or "")
		# Concise canonical text from trace fields
		obs = obj.get("obs", {})
		plan = obj.get("plan", {})
		action = obj.get("action", {})
		result = obj.get("result", {})
		parts: List[str] = []
		if isinstance(obs, dict):
			parts.append(str(obs.get("content", "")))
		if isinstance(plan, dict):
			subgoals = plan.get("subgoals")
			if isinstance(subgoals, list):
				parts.extend([str(s) for s in subgoals])
		if isinstance(action, dict):
			parts.append(json.dumps(action, ensure_ascii=False))
		if isinstance(result, dict):
			parts.append(json.dumps(result, ensure_ascii=False))
		text = " \n ".join([p for p in parts if p]).strip()
		return uid, text

	@staticmethod
	def _extract_ts_and_quality(obj: Dict[str, Any]) -> Tuple[float | None, float]:
		ts_epoch: float | None = None
		# Try multiple timestamp locations
		for key in ("ts", "timestamp", "time"):
			try:
				val = obj.get(key)
				if isinstance(val, (int, float)):
					ts_epoch = float(val)
					break
				if isinstance(val, str) and val:
					# Support ISO8601 with 'Z'
					s = val.strip().replace("Z", "+00:00")
					try:
						dt = datetime.fromisoformat(s)
						if dt.tzinfo is None:
							dt = dt.replace(tzinfo=timezone.utc)
						ts_epoch = dt.timestamp()
						break
					except Exception:
						pass
			except Exception:
				continue
		# Quality heuristic: prefer successful, low-risk items
		qual = 0.5
		try:
			res = obj.get("result", {}) if isinstance(obj, dict) else {}
			status = str(res.get("status", "")).lower()
			ok = 1.0 if status == "ok" else 0.0
			crit = obj.get("critique", {}) if isinstance(obj, dict) else {}
			risk = float(crit.get("risk", 0.5)) if isinstance(crit, dict) else 0.5
			qual = max(0.0, min(1.0, 0.7 * ok + 0.3 * (1.0 - risk)))
		except Exception:
			qual = 0.5
		return ts_epoch, qual

	def _embed(self, texts: List[str]) -> np.ndarray:
		embs = self.model.encode(texts, batch_size=64, show_progress_bar=False, normalize_embeddings=True)
		if isinstance(embs, list):
			embs = np.array(embs, dtype=np.float32)
		return embs.astype(np.float32)

	def fit_from_jsonl(self, files: List[str]) -> int:
		rows: List[MemoryItem] = []
		for fp in files:
			p = Path(fp)
			if not p.exists():
				continue
			with p.open("r", encoding="utf-8") as f:
				for line in f:
					line = line.strip()
					if not line:
						continue
					try:
						obj = json.loads(line)
					except Exception:
						continue
					uid, text = self._row_to_text(obj)
					if not text:
						continue
					if not uid:
						uid = f"auto-{len(rows)}"
					# Optional tag from kind/domain
					kind = None
					try:
						kind = (obj.get("obs") or {}).get("kind")
					except Exception:
						kind = None
					tag_list = [str(kind)] if kind else None
					ts_epoch, qual = self._extract_ts_and_quality(obj)
					rows.append(MemoryItem(uid=uid, text=text, tags=tag_list, ts_epoch=ts_epoch, quality=qual))
		# Dedupe by content hash while preferring later entries (recency bias)
		if rows:
			seen: set[str] = set()
			dedup: List[MemoryItem] = []
			for it in reversed(rows):
				h = str(hash(it.text))
				if h in seen:
					continue
				seen.add(h)
				dedup.append(it)
			rows = list(reversed(dedup))
		if not rows:
			self.items = []
			self.index = None
			return 0
		self.items = rows
		texts = [it.text for it in rows]
		embs = self._embed(texts)
		d = int(embs.shape[1])
		index = self.faiss.IndexFlatIP(d)
		index.add(embs)
		self.index = index
		return len(rows)

	def add(self, uid: str, text: str, tags: List[str] | None = None, ts_epoch: float | None = None, quality: float = 0.5) -> None:
		if not text:
			return
		it = MemoryItem(uid=uid, text=text, tags=tags, ts_epoch=ts_epoch, quality=max(0.0, min(1.0, float(quality))))
		vec = self._embed([text])
		if self.index is None:
			d = int(vec.shape[1])
			self.index = self.faiss.IndexFlatIP(d)
		self.index.add(vec)
		self.items.append(it)

	def query(
		self,
		text: str,
		k: int = 5,
		recency_weight: float = 0.0,
		include_tags: List[str] | None = None,
		exclude_tags: List[str] | None = None,
		quality_weight: float = 0.0,
		max_age_days: float | None = None,
	) -> List[Dict[str, Any]]:
		if self.index is None or not self.items:
			return []
		q = self._embed([text])
		# Retrieve top-2k to allow light recency reweighting, then cut to k
		topn = min(max(2 * k, k), len(self.items))
		scores, idxs = self.index.search(q, topn)
		out: List[Dict[str, Any]] = []
		now_ts = datetime.now(timezone.utc).timestamp()
		for score, idx in zip(scores[0], idxs[0]):
			if idx < 0 or idx >= len(self.items):
				continue
			it = self.items[int(idx)]
			# Tag filter
			if include_tags:
				tags = set([t for t in (it.tags or []) if t])
				if not tags.intersection(include_tags):
					continue
			if exclude_tags:
				tags = set([t for t in (it.tags or []) if t])
				if tags.intersection(exclude_tags):
					continue
			# TTL filter
			if max_age_days is not None and it.ts_epoch is not None:
				age_days = (now_ts - float(it.ts_epoch)) / 86400.0
				if age_days > float(max_age_days):
					continue
			adj_score = float(score)
			if quality_weight:
				adj_score = float(adj_score + float(quality_weight) * (float(it.quality) - 0.5))
			out.append({
				"uid": it.uid,
				"score": float(adj_score),
				"text": it.text,
				"pos": int(idx),
				"tags": it.tags or [],
				"ts": (float(it.ts_epoch) if it.ts_epoch is not None else None),
				"quality": float(it.quality),
			})
		# Apply a simple linear recency bonus: newer items (higher pos) get a small boost
		if recency_weight and out:
			n = float(len(self.items))
			for r in out:
				pos = float(r.get("pos", 0))
				rec = (pos / max(1.0, n))
				r["score"] = float(r["score"] + recency_weight * rec)
			out.sort(key=lambda x: x.get("score", 0.0), reverse=True)
		return out[:k]

	def save(self, out_dir: str) -> None:
		if self.index is None:
			raise RuntimeError("memory index is empty; build before saving")
		faiss, _ = _try_imports()
		od = Path(out_dir)
		od.mkdir(parents=True, exist_ok=True)
		faiss.write_index(self.index, str(od / "index.faiss"))
		with (od / "items.jsonl").open("w", encoding="utf-8") as f:
			for it in self.items:
				f.write(json.dumps({
					"uid": it.uid,
					"text": it.text,
					"tags": it.tags or [],
					"ts": (float(it.ts_epoch) if it.ts_epoch is not None else None),
					"quality": float(it.quality),
				}, ensure_ascii=False) + "\n")
		with (od / "meta.json").open("w", encoding="utf-8") as f:
			json.dump({"model_name": self.model_name}, f)

	@classmethod
	def load(cls, in_dir: str, device: str | None = None) -> "EpisodicMemory":
		faiss, SentenceTransformer = _try_imports()
		od = Path(in_dir)
		meta = json.loads((od / "meta.json").read_text(encoding="utf-8"))
		mem = EpisodicMemory(model_name=str(meta.get("model_name", "sentence-transformers/all-MiniLM-L6-v2")), device=device)
		mem.index = faiss.read_index(str(od / "index.faiss"))
		items: List[MemoryItem] = []
		with (od / "items.jsonl").open("r", encoding="utf-8") as f:
			for line in f:
				obj = json.loads(line)
				items.append(MemoryItem(
					uid=str(obj.get("uid", "")),
					text=str(obj.get("text", "")),
					tags=list(obj.get("tags", [])),
					ts_epoch=(float(obj.get("ts")) if obj.get("ts") is not None else None),
					quality=float(obj.get("quality", 0.5)),
				))
		mem.items = items
		return mem

