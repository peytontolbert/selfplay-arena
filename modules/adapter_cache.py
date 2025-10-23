from __future__ import annotations
import logging
import os

import threading
from pathlib import Path
from typing import Dict, Optional, Tuple, Any


class AdapterCache:
	"""
	Thread-safe cache for loading/retrieving LoRA/PEFT adapters on demand.
	Maintains a mapping (base_model_id, adapter_dir) -> (tokenizer, model).
	Caller owns inference usage; this class does not schedule devices.
	"""

	_lock = threading.Lock()
	_cache: Dict[Tuple[str, str], Tuple[Any, Any]] = {}

	@classmethod
	def get(cls, base_model: str, adapter_dir: str) -> Tuple[Any, Any]:
		key = (str(base_model), str(adapter_dir))
		with cls._lock:
			if key in cls._cache:
				return cls._cache[key]
			# Lazy load tokenizer+model with adapter
			from transformers import AutoTokenizer, AutoModelForCausalLM  # type: ignore
			from peft import PeftModel  # type: ignore
			import torch  # type: ignore
			try:
				from modules.paths import get_models_root  # type: ignore
				_cache_dir = str(get_models_root())
			except Exception:
				_cache_dir = None  # type: ignore[assignment]
			tok = AutoTokenizer.from_pretrained(base_model, **({"cache_dir": _cache_dir} if _cache_dir else {}))  # type: ignore
			if getattr(tok, "pad_token_id", None) is None:
				try:
					tok.pad_token_id = tok.eos_token_id
				except Exception:
					pass
			# Respect torchrun LOCAL_RANK when present to bind each process to its GPU
			device_map: Optional[str] = os.environ.get("HF_DEVICE_MAP") or "auto"
			try:
				if (device_map is None or str(device_map).strip().lower() == "auto") and os.environ.get("LOCAL_RANK") is not None:
					lr = int(os.environ.get("LOCAL_RANK", "0") or 0)
					if lr >= 0:
						device_map = f"cuda:{lr}"
			except Exception:
				pass
			base = AutoModelForCausalLM.from_pretrained(
				base_model,
				device_map=device_map,
				torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
                **({"cache_dir": _cache_dir} if _cache_dir else {})
			)
			peft_model = PeftModel.from_pretrained(base, adapter_dir)
			cls._cache[key] = (tok, peft_model)
			return cls._cache[key]