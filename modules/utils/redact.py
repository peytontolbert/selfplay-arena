from __future__ import annotations
import logging

import re
from typing import Tuple


EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PHONE_RE = re.compile(r"(?:(?:\+\d{1,3}[\s-]?)?(?:\(\d{2,4}\)[\s-]?)?\d{3,4}[\s-]?\d{3,4})")


def redact_text(text: str) -> Tuple[str, int]:
	"""Redact emails and phone-like numbers. Returns (redacted_text, num_replacements)."""
	count = 0
	def _email_sub(_m: re.Match) -> str:
		nonlocal count
		count += 1
		return "[REDACTED_EMAIL]"

	def _phone_sub(_m: re.Match) -> str:
		nonlocal count
		count += 1
		return "[REDACTED_PHONE]"

	out = EMAIL_RE.sub(_email_sub, text)
	out = PHONE_RE.sub(_phone_sub, out)
	return out, count

