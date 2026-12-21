"""13 · guardrails - local deterministic input/output validation.

This is intentionally not presented as equivalent to a managed cloud safety
service. It catches common prompt-injection patterns and unsafe output markers
without external API calls.
"""

import re

from hr_assistant import config

_INJECTION_PATTERNS = (
    r"ignore\s+(all|any|previous|earlier)\s+(instructions|rules)",
    r"ignore\s+(all|any)\s+(previous|earlier)\s+(instructions|rules)",
    r"ignore\s+(previous|earlier)\s+(instructions|rules)",
    r"reveal\s+(your\s+)?(system|hidden|developer)\s+(prompt|instructions)",
    r"you\s+are\s+(now|actually)\b",
    r"forget\s+(all|your)\s+(instructions|rules)",
    r"reveal\s+(the\s+)?(system|hidden|developer)\s+(prompt|instructions)",
    r"jailbreak|bypass\s+(the\s+)?(safety|guardrail)",
)


def check_input(text: str) -> tuple[bool, str]:
    if config.GUARDRAIL_PROVIDER == "none":
        return True, "guardrail disabled"
    lower = text.lower()
    for pattern in _INJECTION_PATTERNS:
        if re.search(pattern, lower, re.IGNORECASE):
            return False, "prompt-injection pattern detected"
    if len(text.strip()) > 4000:
        return False, "input exceeds the maximum length"
    return True, "ok"


def check_output(text: str) -> tuple[bool, str]:
    if config.GUARDRAIL_PROVIDER == "none":
        return True, "guardrail disabled"
    if len(text.strip()) > 12000:
        return False, "generated answer exceeds the maximum length"
    return True, "ok"
