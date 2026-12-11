from datetime import datetime, timedelta


def scenario_time(start, timestamp_ms):
    if start.tzinfo is None or start.utcoffset() is None:
        raise ValueError("Scenario start must include a timezone")
    if timestamp_ms < 0:
        raise ValueError("Video timestamp must not be negative")
    return start + timedelta(milliseconds=timestamp_ms)


def simulated_telemetry(timestamp_ms, duration_ms, battery_start=100, battery_end=30):
    progress = min(timestamp_ms / duration_ms, 1) if duration_ms > 0 else 0
    return {
        "battery_percent": round(battery_start + (battery_end - battery_start) * progress, 1),
        "altitude_m": 25.0,
        "source": "simulated",
    }