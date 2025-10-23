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
			# Load via HFClient for consistent device/dtype/cache behavior
			from modules.hf_client import HFClient  # type: ignore
			client = HFClient.get_cached(base_model)
			client.attach_adapter(adapter_dir)
			cls._cache[key] = (client.tokenizer, client.model)
			return cls._cache[key]