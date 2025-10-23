from __future__ import annotations

import logging
import os
from pathlib import Path
from datetime import datetime
from typing import Optional


def _should_redact() -> bool:
	try:
		v = os.environ.get("AGI_LLM_REDACT_LOGS", "1").strip()
		return v not in ("0", "false", "False")
	except Exception:
		return True


def _redact(text: str) -> str:
	if not _should_redact():
		return text
	try:
		from modules.utils.redact import redact_text  # type: ignore
		t, _ = redact_text(text)
		return t
	except Exception:
		return text


class PromptLogger:
	"""Unified, PII-safe prompt/response logger.

	- Respects AGI_LLM_REDACT_LOGS env (on by default)
	- Writes to data/logs with timestamped filenames
	- Optional echo to stdout when echo=True
	"""

	def __init__(self, component: str, echo: bool = False) -> None:
		self.component = component
		self.echo = echo
		try:
			from paths import get_data_root  # type: ignore
			self.log_dir = get_data_root() / "logs"
		except Exception:
			root = Path.cwd()
			self.log_dir = root / "data" / "logs"
		try:
			self.log_dir.mkdir(parents=True, exist_ok=True)
		except Exception:
			pass

	def _ts(self) -> str:
		try:
			return datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
		except Exception:
			return "00000000T000000Z"

	def log_text(self, kind: str, text: str) -> Optional[Path]:
		safe = _redact(text)
		if self.echo:
			try:
				print(f"[{self.component.upper()} {kind.upper()}]\n" + safe)
			except Exception:
				pass
		try:
			p = self.log_dir / f"{self.component}_{kind}_{self._ts()}.txt"
			p.write_text(safe, encoding="utf-8")
			return p
		except Exception:
			return None


def get_prompt_logger(component: str, enabled: bool, echo: bool = False) -> Optional[PromptLogger]:
	"""Return a PromptLogger when enabled, else None.

	Centralizes a common pattern scattered across harness/planner/verifier.
	"""
	try:
		return PromptLogger(component, echo=bool(echo)) if bool(enabled) else None
	except Exception:
		return None

