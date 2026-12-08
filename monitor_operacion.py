from __future__ import annotations

import json
import threading
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional


BASE_DIR = Path(__file__).parent
LOG_DIR = BASE_DIR / "logs"
EVENTS_PATH = LOG_DIR / "operacion.jsonl"
MAX_LOG_EVENTS = 10_000
_lock = threading.Lock()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def registrar_evento(
    *,
    operation: str,
    status: str,
    duration_ms: float,
    intent: Optional[str] = None,
    confidence: Optional[float] = None,
    error: Optional[str] = None,
) -> None:
    event = {
        "timestamp": _utc_now(),
        "operation": operation,
        "status": status,
        "duration_ms": round(duration_ms, 3),
    }
    if intent:
        event["intent"] = intent
    if confidence is not None:
        event["confidence"] = round(confidence, 6)
    if error:
        event["error"] = error

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with _lock:
        with EVENTS_PATH.open("a", encoding="utf-8") as log_file:
            log_file.write(json.dumps(event, ensure_ascii=False) + "\n")

        with EVENTS_PATH.open("r", encoding="utf-8") as log_file:
            event_count = sum(1 for _ in log_file)
        if event_count > MAX_LOG_EVENTS:
            with EVENTS_PATH.open("r", encoding="utf-8") as log_file:
                lines = log_file.readlines()
            with EVENTS_PATH.open("w", encoding="utf-8") as log_file:
                log_file.writelines(lines[-MAX_LOG_EVENTS:])


def leer_resumen(limit: int = 500) -> dict:
    if not EVENTS_PATH.is_file():
        return {
            "total_requests": 0,
            "successes": 0,
            "errors": 0,
            "success_rate": 0.0,
            "average_duration_ms": 0.0,
            "operations": {},
            "recent_events": [],
        }

    events = []
    with _lock:
        with EVENTS_PATH.open("r", encoding="utf-8") as log_file:
            for line in log_file:
                if line.strip():
                    try:
                        events.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue

    selected = events[-limit:]
    operation_counts = defaultdict(lambda: {"total": 0, "success": 0, "error": 0})
    duration_total = 0.0
    successes = 0
    errors = 0

    for event in selected:
        operation = event.get("operation", "unknown")
        operation_counts[operation]["total"] += 1
        if event.get("status") == "success":
            successes += 1
            operation_counts[operation]["success"] += 1
        else:
            errors += 1
            operation_counts[operation]["error"] += 1
        duration_total += float(event.get("duration_ms", 0.0))

    total = len(selected)
    return {
        "total_requests": total,
        "successes": successes,
        "errors": errors,
        "success_rate": successes / total if total else 0.0,
        "average_duration_ms": duration_total / total if total else 0.0,
        "operations": dict(operation_counts),
        "recent_events": selected[-20:],
    }
