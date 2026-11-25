"""Bounded scalar observations only; importing this module never imports a model."""
from datetime import datetime, timezone
import math
import time

FORMAT = "omni-live-context-v1"
MAX_SAFE_INTEGER = (1 << 53) - 1


class LiveContextTelemetry:
    def __init__(self, *, monotonic=time.monotonic, utc_now=None, interval_seconds=0.25):
        if not math.isfinite(interval_seconds) or interval_seconds <= 0:
            raise ValueError("context telemetry interval must be positive")
        self.monotonic = monotonic
        self.utc_now = utc_now or (lambda: datetime.now(timezone.utc).isoformat(timespec="milliseconds"))
        self.interval = interval_seconds
        self.last_emitted = None

    def observe(self, count, maximum, attention_epoch):
        if any(type(value) is not int or not 0 <= value <= MAX_SAFE_INTEGER
               for value in (count, maximum, attention_epoch)) or maximum < 1 or count > maximum:
            raise ValueError("context telemetry requires actual bounded scalar counts")
        now = self.monotonic()
        if not math.isfinite(now):
            raise ValueError("context telemetry clock is invalid")
        if self.last_emitted is not None and now - self.last_emitted < self.interval:
            return None
        self.last_emitted = now
        return {"format": FORMAT, "tokenCount": count, "capacityTokens": maximum,
                "attentionEpoch": attention_epoch, "observedAt": self.utc_now()}
