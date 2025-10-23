import logging
from typing import Any, Dict, List, Optional
import os
from pathlib import Path
from .paths import get_models_root  # type: ignore

_MODEL_CACHE: Dict[str, "HFClient"] = {}


class HFClient:
	def __init__(self, model_id: str = "meta-llama/Llama-3.1-8B-Instruct", device_map: Optional[str] = "auto", torch_dtype: Optional[str] = None, max_memory: Optional[Dict[Any, str]] = None) -> None:
		try:
			import torch  # type: ignore
			from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore
		except Exception as e:
			raise RuntimeError("transformers/torch not installed: pip install -r requirements.txt") from e
		self.model_id = model_id
		try:
			cache_dir = str(get_models_root())
			Path(cache_dir).mkdir(parents=True, exist_ok=True)
		except Exception:
			cache_dir = None  # type: ignore[assignment]
		self.tokenizer = AutoTokenizer.from_pretrained(model_id, **({"cache_dir": cache_dir} if cache_dir else {}))
		# Allow env overrides and torchrun rank binding
		env_device_map = os.environ.get("HF_DEVICE_MAP") or device_map
		try:
			# If running under torchrun and device_map wasn't explicitly set, bind to this rank's GPU
			if (env_device_map is None or str(env_device_map).strip().lower() == "auto") and os.environ.get("LOCAL_RANK") is not None:
				lr = int(os.environ.get("LOCAL_RANK", "0") or 0)
				env_device_map = f"cuda:{lr}" if lr >= 0 else env_device_map
		except Exception:
			pass
		env_dtype = os.environ.get("HF_TORCH_DTYPE") or torch_dtype
		dtype = None
		if env_dtype == "float16":
			dtype = torch.float16
		elif env_dtype == "bfloat16":
			dtype = torch.bfloat16
		elif env_dtype is None and torch.cuda.is_available():
			# Prefer BF16 if supported, else FP16 for faster GPU inference
			try:
				if hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported():
					dtype = torch.bfloat16
				else:
					dtype = torch.float16
			except Exception:
				dtype = torch.float16
		try:
			extra_args: Dict[str, Any] = ({"cache_dir": cache_dir} if cache_dir else {})
			if max_memory is not None:
				extra_args["max_memory"] = max_memory
			self.model = AutoModelForCausalLM.from_pretrained(
				model_id,
				device_map=env_device_map,
				torch_dtype=dtype,
				**extra_args
			)
		except Exception as e:
			# Graceful low-memory fallback: load on CPU if CUDA OOM or device map fails
			try:
				extra_args = ({"cache_dir": cache_dir} if cache_dir else {})  # type: ignore[assignment]
				if max_memory is not None:
					extra_args["max_memory"] = max_memory  # type: ignore[index]
				self.model = AutoModelForCausalLM.from_pretrained(
					model_id,
					device_map="cpu",
					**extra_args
				)
			except Exception as e2:
				raise e
		# Save dtype for autocast
		self._dtype = dtype
		# Prefer faster attention kernels when available; disable sliding window warnings
		try:
			# Explicitly set attention implementation if configurable
			if hasattr(self.model, "config"):
				cfg = self.model.config
				# Disable sliding window settings that sdpa does not support
				if hasattr(cfg, "sliding_window"):
					try:
						setattr(cfg, "sliding_window", None)
					except Exception:
						pass
				if hasattr(cfg, "use_sliding_window"):
					try:
						setattr(cfg, "use_sliding_window", False)
					except Exception:
						pass
				if hasattr(cfg, "sliding_window_size"):
					try:
						setattr(cfg, "sliding_window_size", 0)
					except Exception:
						pass
				if hasattr(cfg, "use_cache"):
					setattr(cfg, "use_cache", True)
				# Prefer flash-attn2 if available and requested; else SDPA
				attn_impl = "sdpa"
				if os.environ.get("HF_FLASH_ATTN", "0") in ("1", "true", "True"):
					try:
						import flash_attn  # type: ignore  # noqa: F401
						attn_impl = "flash_attention_2"
					except Exception:
						attn_impl = "sdpa"
				if hasattr(cfg, "attn_implementation"):
					setattr(cfg, "attn_implementation", attn_impl)
				if hasattr(self.model, "generation_config"):
					if hasattr(self.model.generation_config, "use_cache"):
						self.model.generation_config.use_cache = True  # type: ignore[attr-defined]
					if hasattr(self.model.generation_config, "sliding_window"):
						try:
							self.model.generation_config.sliding_window = None  # type: ignore[attr-defined]
						except Exception:
							pass
		except Exception:
			pass
		# Ensure model is on GPU if available
		try:
			if torch.cuda.is_available():
				# Respect torchrun LOCAL_RANK when present
				try:
					if os.environ.get("LOCAL_RANK") is not None:
						lr = int(os.environ.get("LOCAL_RANK", "0") or 0)
						if lr >= 0 and hasattr(torch.cuda, "set_device"):
							torch.cuda.set_device(lr)
				except Exception:
					pass
				current = str(self.model.device)
				if "cuda" not in current:
					# Attempt to move to CUDA; if it fails due to OOM, continue on CPU
					try:
						self.model.to("cuda")
					except Exception:
						pass
			# Enable TF32 on Ampere+ for faster matmul where acceptable
			try:
				torch.backends.cuda.matmul.allow_tf32 = True  # type: ignore[attr-defined]
				torch.backends.cudnn.allow_tf32 = True  # type: ignore[attr-defined]
				if hasattr(torch, "set_float32_matmul_precision"):
					torch.set_float32_matmul_precision("high")  # type: ignore[attr-defined]
			except Exception:
				pass
		except Exception:
			pass

	@classmethod
	def get_cached(cls, model_id: str) -> "HFClient":
		client = _MODEL_CACHE.get(model_id)
		if client is None:
			client = HFClient(model_id=model_id)
			_MODEL_CACHE[model_id] = client
		return client

	def attach_adapter(self, adapter_dir: Optional[str]) -> None:
		"""Optionally load a PEFT adapter onto the base model if available."""
		if not adapter_dir:
			return
		try:
			from peft import PeftModel  # type: ignore
			self.model = PeftModel.from_pretrained(self.model, adapter_dir)
		except Exception:
			# Silently continue if PEFT not installed or adapter invalid
			pass

	def generate(self, prompt: str, max_new_tokens: int = 128, temperature: float = 0.0, top_p: Optional[float] = None, top_k: Optional[int] = None, stop: Optional[List[str]] = None, grammar: Optional[str] = None) -> str:
		import torch  # type: ignore
		inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
		do_sample = temperature > 0.0
		# Try grammar-constrained decoding via Outlines if requested
		if grammar:
			try:
				import outlines  # type: ignore
				from outlines.models.transformers import Transformers  # type: ignore
				# Map known grammar shorthands to a conservative regex that discourages
				# docstrings and line comments in Python function bodies.
				def _python_body_minimal_regex() -> str:
					# Matches up to max_new_tokens lines consisting of optional indentation
					# and any non-newline characters, but forbids lines starting with
					# triple quotes or '#'. Negative lookaheads apply per line.
					# Note: This is a best-effort regex; Outlines enforces it token by token.
					return r"(?:[ \t]*(?!#)(?!\"\"\"|''')[^\n]*\n?){1," + str(max(1, int(max_new_tokens))) + r"}"
				pattern = None
				if grammar == "python_function_body_minimal":
					pattern = _python_body_minimal_regex()
				else:
					# Allow passing a raw regex as grammar string
					pattern = str(grammar)
				omodel = Transformers(self.model, self.tokenizer)
				gen = outlines.generate.regex(omodel, pattern)
				# Outlines handles sampling internally; pass temperature when sampling
				kwargs: Dict[str, Any] = {}
				if do_sample:
					kwargs["temperature"] = float(temperature)
					if top_p is not None:
						kwargs["top_p"] = float(top_p)
					if top_k is not None:
						kwargs["top_k"] = int(top_k)
				# Execute constrained generation. If anything fails, fall back below.
				text = str(gen(prompt, max_tokens=int(max_new_tokens), **kwargs))
				# Heuristic to drop echoed prompt
				if text.startswith(prompt):
					text = text[len(prompt):]
				text = text.lstrip("\n").rstrip()
				# Optional post-hoc stop handling for safety
				try:
					if stop:
						cut = len(text)
						for s in stop:
							if not s:
								continue
							idx = text.find(s)
							if idx != -1:
								cut = min(cut, idx)
						text = text[:cut]
				except Exception:
					pass
				return text
			except Exception:
				# Fall back to vanilla generation below
				pass
		with torch.inference_mode():
			gen_kwargs: Dict[str, Any] = {
				"max_new_tokens": max_new_tokens,
				"do_sample": do_sample,
				"pad_token_id": self.tokenizer.eos_token_id,
			}
			if do_sample:
				gen_kwargs["temperature"] = temperature
				if top_p is not None:
					gen_kwargs["top_p"] = float(top_p)
				if top_k is not None:
					gen_kwargs["top_k"] = int(top_k)
			# Remove sampler-only params to avoid warnings
			if not do_sample:
				if hasattr(self.model.generation_config, "top_p"):
					try:
						self.model.generation_config.top_p = None  # type: ignore[attr-defined]
					except Exception:
						pass
				if hasattr(self.model.generation_config, "top_k"):
					try:
						self.model.generation_config.top_k = None  # type: ignore[attr-defined]
					except Exception:
						pass
				if hasattr(self.model.generation_config, "temperature"):
					try:
						self.model.generation_config.temperature = None  # type: ignore[attr-defined]
					except Exception:
						pass
			# Autocast to configured dtype
			try:
				if torch.cuda.is_available() and self._dtype in (torch.float16, torch.bfloat16):
					with torch.amp.autocast("cuda", dtype=self._dtype):  # type: ignore[attr-defined]
						output = self.model.generate(**inputs, **gen_kwargs)
				else:
					output = self.model.generate(**inputs, **gen_kwargs)
			except Exception:
				output = self.model.generate(**inputs, **gen_kwargs)
		text = self.tokenizer.decode(output[0], skip_special_tokens=True)
		# Heuristic to return only the completion while preserving leading indentation
		if text.startswith(prompt):
			text = text[len(prompt) :]
		else:
			text = text
		# Optional post-hoc stop truncation by strings
		try:
			if stop:
				cut = len(text)
				for s in stop:
					if not s:
						continue
					idx = text.find(s)
					if idx != -1:
						cut = min(cut, idx)
				text = text[:cut]
		except Exception:
			pass
		return text.lstrip("\n").rstrip()

	def generate_batch(self, prompts: List[str], max_new_tokens: int = 128, temperature: float = 0.0, top_p: Optional[float] = None, top_k: Optional[int] = None) -> List[str]:
		import torch  # type: ignore
		do_sample = temperature > 0.0
		enc = self.tokenizer(prompts, return_tensors="pt", padding=True, truncation=True)
		enc = {k: v.to(self.model.device) for k, v in enc.items()}
		gen_kwargs: Dict[str, Any] = {
			"max_new_tokens": max_new_tokens,
			"do_sample": do_sample,
			"pad_token_id": self.tokenizer.eos_token_id,
		}
		if do_sample:
			gen_kwargs["temperature"] = temperature
			if top_p is not None:
				gen_kwargs["top_p"] = float(top_p)
			if top_k is not None:
				gen_kwargs["top_k"] = int(top_k)
		with torch.inference_mode():
			if torch.cuda.is_available() and self._dtype in (torch.float16, torch.bfloat16):
				with torch.amp.autocast("cuda", dtype=self._dtype):  # type: ignore[attr-defined]
					out = self.model.generate(**enc, **gen_kwargs)
			else:
				out = self.model.generate(**enc, **gen_kwargs)
		texts = self.tokenizer.batch_decode(out, skip_special_tokens=True)
		# Trim echoes where possible, preserving leading indentation
		cleaned: List[str] = []
		for p, t in zip(prompts, texts):
			if t.startswith(p):
				cleaned.append(t[len(p):].lstrip("\n").rstrip())
			else:
				cleaned.append(t.lstrip("\n").rstrip())
		return cleaned

	def chat(self, messages: List[Dict[str, str]], max_new_tokens: int = 128, temperature: float = 0.0, top_p: Optional[float] = None, top_k: Optional[int] = None, stop: Optional[List[str]] = None, grammar: Optional[str] = None) -> str:
		# Try chat template if available
		prompt = None
		if hasattr(self.tokenizer, "apply_chat_template"):
			try:
				prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
			except Exception:
				prompt = None
		if prompt is None:
			# Fallback to simple concat
			parts: List[str] = []
			for m in messages:
				role = m.get("role", "user")
				content = m.get("content", "")
				parts.append(f"{role}: {content}")
			prompt = "\n".join(parts) + "\nassistant:"
		# If a grammar is requested, route through generate() with grammar to enable
		# constrained decoding for chat-style prompts as well.
		return self.generate(prompt, max_new_tokens=max_new_tokens, temperature=temperature, top_p=top_p, top_k=top_k, stop=stop, grammar=grammar)