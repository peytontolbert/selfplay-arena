import logging
from typing import Any, Dict, Optional, List, Tuple
from pathlib import Path
from datetime import datetime

from modules.hf_client import HFClient
from modules.utils.prompt_logger import PromptLogger, get_prompt_logger  # type: ignore
from modules.ops.tracing import trace_span, meter_cost  # type: ignore
from tools.artifact_cache import is_enabled as cache_enabled, get_cached_text as cache_get, set_cached_text as cache_set  # type: ignore

try:
	import yaml  # type: ignore
except Exception:
	yaml = None

# Reuse actuator parsing/coercion to salvage slightly malformed outputs
try:
	from agi_dw.core.actuator.parse import coerce_flat_yaml  # type: ignore
except Exception:
	def coerce_flat_yaml(_: str) -> Dict[str, Any]:  # fallback no-op
		return {}

import re
import json
import os


def verify_sequence(
	sequence: Dict[str, Any],
	state_requirements: Optional[Dict[int, List[str]]] = None,
	validation_points: Optional[List[Dict[str, Any]]] = None
) -> Dict[str, Any]:
	"""Verify sequence execution against requirements and validation points."""
	results = {
		"state_requirements": {
			"satisfied": [],
			"missing": []
		},
		"validation_points": []
	}
	
	# Check state requirements
	if state_requirements:
		for step_idx, required in state_requirements.items():
			step = sequence.get("steps", [])[step_idx] if step_idx < len(sequence.get("steps", [])) else None
			if step:
				state = step.get("state", {})
				for req in required:
					if _check_state_requirement(state, req):
						results["state_requirements"]["satisfied"].append(req)
					else:
						results["state_requirements"]["missing"].append(req)
						
	# Check validation points
	if validation_points:
		for point in validation_points:
			step_idx = point.get("step")
			check = point.get("check")
			step = sequence.get("steps", [])[step_idx] if step_idx < len(sequence.get("steps", [])) else None
			
			if step and check:
				passed, details = _check_validation_point(step, check)
				results["validation_points"].append({
					"step": step_idx,
					"check": check,
					"passed": passed,
					"details": details
				})
				
	return results

def _check_state_requirement(state: Dict[str, Any], requirement: str) -> bool:
	"""Check if a state requirement is satisfied."""
	# Handle form state
	if requirement.startswith("form."):
		field = requirement.split(".", 1)[1]
		return bool(state.get("form_state", {}).get(field))
		
	# Handle navigation state
	if requirement.startswith("nav."):
		page = requirement.split(".", 1)[1]
		return page in state.get("navigation_history", [])
		
	# Handle element state
	if requirement.startswith("element."):
		selector = requirement.split(".", 1)[1]
		return bool(state.get("dom_state", {}).get(selector))
		
	return False

def _check_validation_point(step: Dict[str, Any], check: str) -> Tuple[bool, str]:
	"""Check if a validation point passes."""
	state = step.get("state", {})
	observation = step.get("observation", {})
	
	# Handle form validation
	if check.startswith("form."):
		field = check.split(".", 1)[1]
		if field in state.get("form_state", {}):
			return True, f"Form field {field} is set"
		return False, f"Form field {field} not found"
		
	# Handle element validation
	if check.startswith("element."):
		selector = check.split(".", 1)[1]
		if selector in state.get("dom_state", {}):
			return True, f"Element {selector} found"
		return False, f"Element {selector} not found"
		
	# Handle content validation
	if check.startswith("content."):
		text = check.split(".", 1)[1]
		if text.lower() in str(observation.get("content", "")).lower():
			return True, f"Content '{text}' found"
		return False, f"Content '{text}' not found"
		
	return False, "Unknown validation check"

def verify_trace_snippet(
	trace: Dict[str, Any],
	model: str = "qwen3:8b",
	timeout_sec: int = 8,
	use_llm: bool = True,
	require_llm: bool = False,
	backend: str = "hf",
	log_prompts: bool = False,
	adapter_dir: str | None = None,
	structured_mode: str = "none",
) -> Dict[str, Any]:
	"""
	LLM verifier with optional strict mode. HF backend only.
	Prompts require YAML output; we parse YAML (or JSON fallback) to a dict.
	"""
	if use_llm:
		with trace_span("verify_trace", {"backend": backend, "structured": structured_mode}):
			logger = get_prompt_logger("verifier", bool(log_prompts), echo=bool(log_prompts))
			def _log(kind: str, text: str) -> None:
				logger.log_text(kind, text)
			def _red(s: str) -> str:
				try:
					from agi_dw.core.utils.redact import redact_text  # type: ignore
					rs, _ = redact_text(s)
					return rs
				except Exception:
					return s
			if backend == "hf":
				try:
					# Prefer local PEFT adapter if provided
					if adapter_dir:
						try:
							from agi_dw.core.llm.adapter_cache import AdapterCache  # type: ignore
							tok, peft_model = AdapterCache.get(model, adapter_dir)
							prompt = (
								"You are a strict verifier. Given a trace snippet, output ONLY a YAML mapping with keys"
								" success_prob (float 0..1), risk (float 0..1), critique (short string). No prose.\n"
								"Example:\nsuccess_prob: 0.72\nrisk: 0.18\ncritique: brief reason\n\n"
								"Trace (YAML or JSON content below; do NOT echo it):\n" + str(trace)
							)
							if log_prompts:
								_log("prompt", prompt)
							enc = tok(prompt, return_tensors="pt").to(peft_model.device)
							with torch.inference_mode():
								out_ids = peft_model.generate(
									**enc,
									max_new_tokens=200,
									do_sample=False,
									num_beams=1,
								)
							text = tok.decode(out_ids[0], skip_special_tokens=True)
							try:
								meter_cost("verify_llm", 1.0)
							except Exception:
								pass
							if log_prompts:
								_log("response", text)
							parsed: Dict[str, Any] = _robust_struct_parse(text)
						except Exception as e:
							if log_prompts:
								print(f"[HF VERIFY WARN] Adapter load failed: {e}")
							parsed = {}
							text = ""
					else:
						parsed = {}
						text = ""
					# Fallback to shared HF client (base model)
					if not parsed:
						# Optional structured decoding via Outlines (JSON schema)
						if structured_mode == "json":
							try:
								# Lazy import outlines; optional dependency
								from outlines import models as _out_models  # type: ignore
								from outlines import generate as _out_generate  # type: ignore
								schema = {
									"type": "object",
									"properties": {
										"success_prob": {"type": "number", "minimum": 0.0, "maximum": 1.0},
										"risk": {"type": "number", "minimum": 0.0, "maximum": 1.0},
										"critique": {"type": "string"},
										"validation_results": {
											"type": "object",
											"properties": {
												"state_requirements": {
													"type": "object",
													"properties": {
														"satisfied": {"type": "array", "items": {"type": "string"}},
														"missing": {"type": "array", "items": {"type": "string"}}
													}
												},
												"validation_points": {
													"type": "array",
													"items": {
														"type": "object",
														"properties": {
															"step": {"type": "integer"},
															"check": {"type": "string"},
															"passed": {"type": "boolean"},
															"details": {"type": "string"}
														},
														"required": ["step", "check", "passed"]
													}
												}
											}
										}
									},
									"required": ["success_prob", "risk", "critique"],
									"additionalProperties": False,
								}
								base_prompt = (
									"You are a strict verifier. Given a trace snippet, return ONLY a JSON object with:\n"
									"1. success_prob (0..1): Overall success probability\n"
									"2. risk (0..1): Overall risk assessment\n"
									"3. critique: Brief explanation\n"
									"4. validation_results:\n"
									"   - state_requirements: Track satisfied and missing state elements\n"
									"   - validation_points: Array of validation checks with step, check, passed, and details\n"
									"Example:\n"
									'{"success_prob":0.8,"risk":0.2,"critique":"Login successful","validation_results":{'
									'"state_requirements":{"satisfied":["login_page"],"missing":[]},'
									'"validation_points":[{"step":0,"check":"Form visible","passed":true,"details":"Found #login-form"}]}}\n\n'
									"Trace (YAML/JSON below; do NOT echo it):\n" + str(trace)
								)
								if log_prompts:
									_log("prompt", base_prompt)
								# Optional cache for structured verify
								use_cache = cache_enabled("AGI_VERIFY_CACHE")
								ttl = int(os.environ.get("AGI_VERIFY_CACHE_TTL", "1800") or 1800) if use_cache else 0
								text = ""
								if use_cache:
									cached = cache_get("verifier", [model, "json", base_prompt], ttl)
									if isinstance(cached, str) and cached.strip():
										text = cached
								if not text:
									mdl = _out_models.transformers(model)
									generator = _out_generate.json(mdl, schema)
									text = generator(base_prompt)
									try:
										meter_cost("verify_structured", 1.0)
									except Exception:
										pass
									if use_cache and text:
										cache_set("verifier", [model, "json", base_prompt], str(text))
									if log_prompts:
										_log("response", text)
									parsed = _robust_json_parse(text)
							except Exception:
								parsed = {}
								text = ""
						# Standard YAML-first path
						if not parsed:
							client = HFClient.get_cached(model)
							base_prompt = (
								"You are a strict verifier. Given a trace snippet, output ONLY a YAML mapping with keys"
								" success_prob (float 0..1), risk (float 0..1), critique (short string). No prose.\n"
								"Example:\n"
								"success_prob: 0.72\n"
								"risk: 0.18\n"
								"critique: brief reason\n\n"
								"Trace (YAML or JSON content below; do NOT echo it):\n" + str(trace)
							)
							if log_prompts:
								_log("prompt", base_prompt)
							# Optional cache for YAML verify
							use_cache = cache_enabled("AGI_VERIFY_CACHE")
							ttl = int(os.environ.get("AGI_VERIFY_CACHE_TTL", "1800") or 1800) if use_cache else 0
							text = ""
							if use_cache:
								cached = cache_get("verifier", [model, "yaml", base_prompt], ttl)
								if isinstance(cached, str) and cached.strip():
									text = cached
							if not text:
								text = client.generate(base_prompt, max_new_tokens=200, temperature=0.0)
								try:
									meter_cost("verify_yaml", 1.0)
								except Exception:
									pass
								if use_cache and text:
									cache_set("verifier", [model, "yaml", base_prompt], str(text))
							if log_prompts:
								_log("response", text)
							parsed = _robust_struct_parse(text)
				if "success_prob" not in parsed or "risk" not in parsed:
					retry_prompt = (
						"Return ONLY YAML with exactly these keys: success_prob, risk, critique. No backticks.\n"
						"Example:\nsuccess_prob: 0.5\nrisk: 0.5\ncritique: short\n\nNow respond:"
					)
					if log_prompts:
						_log("prompt", retry_prompt)
					# Optional cache for retry prompt
					use_cache = cache_enabled("AGI_VERIFY_CACHE")
					ttl = int(os.environ.get("AGI_VERIFY_CACHE_TTL", "1800") or 1800) if use_cache else 0
					text_retry = ""
					if use_cache:
						cached = cache_get("verifier", [model, "retry", retry_prompt], ttl)
						if isinstance(cached, str) and cached.strip():
							text_retry = cached
					if not text_retry:
						text_retry = client.generate(retry_prompt, max_new_tokens=120, temperature=0.0)
						try:
							meter_cost("verify_retry", 1.0)
						except Exception:
							pass
					if log_prompts:
						_log("response", text_retry)
					parsed = _robust_struct_parse(text_retry)
					if ("success_prob" not in parsed or "risk" not in parsed) and text_retry:
						coerced = coerce_flat_yaml(text_retry)
						if "success_prob" in coerced and "risk" in coerced:
							parsed = coerced
					# Final regex fallback before failing strict
					if ("success_prob" not in parsed or "risk" not in parsed) and (text_retry or text):
						fallback_src = text_retry or text
						m1 = re.search(r"success_prob\s*[:=]\s*([0-9]*\.?[0-9]+)", fallback_src)
						m2 = re.search(r"risk\s*[:=]\s*([0-9]*\.?[0-9]+)", fallback_src)
						if m1 and m2:
							parsed = {
								"success_prob": float(m1.group(1)),
								"risk": float(m2.group(1)),
								"critique": "",
							}
				# If LLM responded but still unparsable, return conservative defaults instead of failing hard
				if ("success_prob" not in parsed or "risk" not in parsed) and (text_retry or text):
					status = (trace.get("result") or {}).get("status")
					fallback_risk = 0.2 if status == "ok" else 0.6
					fallback_sp = 0.8 if status == "ok" else 0.3
					parsed = {"success_prob": fallback_sp, "risk": fallback_risk, "critique": "unparsable-llm"}
				if "success_prob" in parsed and "risk" in parsed:
					return {
						"success_prob": float(parsed.get("success_prob", 0.5)),
						"risk": float(parsed.get("risk", 0.5)),
						"critique": str(parsed.get("critique", "")),
					}
				if require_llm:
					raise RuntimeError("HF LLM returned no valid YAML verdict")
			except Exception as e:
				if require_llm:
					raise RuntimeError(f"HF LLM call failed: {e}")
		else:
			# HF-only
			pass
	# Heuristic fallback
	return {"success_prob": 0.5, "risk": 0.5, "critique": "no-llm"}


def _robust_json_parse(text: str) -> Dict[str, Any]:
	try:
		return json.loads(text)
	except Exception:
		return {}


def _robust_struct_parse(text: str) -> Dict[str, Any]:
	# YAML first
	if yaml is not None:
		try:
			y = yaml.safe_load(text)
			if isinstance(y, dict):
				return y
		except Exception:
			pass
	# JSON fallback
	t = text.strip()
	if t.startswith("{") and t.endswith("}"):
		try:
			return json.loads(t)
		except Exception:
			return {}
	start = t.find("{")
	end = t.rfind("}")
	if start != -1 and end != -1 and end > start:
		try:
			return json.loads(t[start : end + 1])
		except Exception:
			return {}
	return {}