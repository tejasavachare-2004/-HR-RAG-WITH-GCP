"""18 · tracing - local observability status."""


def enable_tracing() -> None:
    return None


def check_external_tracing() -> tuple[bool, str]:
    return False, "External tracing is disabled; local logging is active."
