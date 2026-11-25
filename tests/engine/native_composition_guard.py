"""Fixture-only observation guard; never a neural/runtime permission."""
import hashlib
import inspect


class NumericLearningStepGuard:
    def __init__(self, actual_method):
        body = inspect.unwrap(actual_method)
        if "steps" not in inspect.signature(body).parameters or "steps" not in body.__code__.co_varnames:
            raise AssertionError("numeric fixture needs the actual bound-step implementation")
        self.code = body.__code__
        self.rejected = 0
        self.observations = []

    def observe(self, frame):
        if frame.f_code is not self.code:
            return
        value = frame.f_locals
        if type(value.get("steps")) is not int or value["steps"] != 0:
            self.rejected += 1
            raise AssertionError("positive or implicit-step training forbidden by numeric fixture")
        self.observations.append({"steps": 0, "source": value.get("source"),
            "textSha256": hashlib.sha256(value["text"].encode()).hexdigest()})
