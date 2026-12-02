"""Fixed native-mode cohorts; no tensor work overlaps scope entry or exit."""
from contextlib import contextmanager
from threading import Condition


def _uncertain_cleanup(error):
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        if any(value is not None and (name.endswith("retirement_owner") or name.endswith("cleanup_error"))
               for name, value in vars(error).items()):
            return error
        error = error.__cause__ or error.__context__
    return None


class UltraModeCohortCleanupError(RuntimeError):
    def __init__(self, owner):
        self.retirement_owner = owner
        self.cleanup_error = owner.cleanup_error
        self.operation_error = owner.failure
        super().__init__("Ultra cohort retains an unretired native scope or device drain")


class OrderedUltraModeCohort:
    """One admitted fixed batch, with original scopes created on their lanes."""
    def __init__(self, width, make_lane):
        if type(width) is not int or not 2 <= width <= 17:
            raise ValueError("Ultra native mode cohorts need a bounded fixed width")
        self.width, self.make_lane = width, make_lane
        self.condition = Condition()
        self.next_entry = 0
        self.entering = None
        self.scopes, self.finished, self.to_exit = {}, set(), set()
        self.failure = self.cleanup_error = None
        self.used = set()

    def abort(self, error=None):
        with self.condition:
            if self.failure is None:
                self.failure = error if error is not None else InterruptedError("Ultra native cohort stopped")
            self.condition.notify_all()

    def _raise_aborted(self):
        if self.failure is not None:
            raise InterruptedError("Ultra native cohort abandoned before delivery") from self.failure

    def require_retired(self):
        # Called after every admitted worker has joined, not from a foreign
        # thread trying to pop a lane's TLS stacks.
        with self.condition:
            if self.scopes or self.to_exit or self.entering is not None or self.cleanup_error is not None:
                raise UltraModeCohortCleanupError(self)

    @contextmanager
    def worker(self, lane, stopped, drain):
        if type(lane) is not int or not 0 <= lane < self.width:
            raise ValueError("Ultra native cohort reached an undeclared lane")
        scope, entered, operation = None, False, None
        try:
            with self.condition:
                if lane in self.used:
                    raise RuntimeError("Ultra native cohort cannot refill or replay a lane")
                self.used.add(lane)
                while self.next_entry != lane and self.failure is None:
                    if stopped():
                        self.abort()
                        break
                    self.condition.wait(.032)
                self._raise_aborted()
                if stopped():
                    raise InterruptedError("Ultra native cohort stopped before scope entry")
                self.entering = lane
            # Entry is ordered, but no condition lock crosses native code.
            # Its own lifecycle journal must recover a partial entry.
            try:
                scope = self.make_lane()
                scope.__enter__()
            except BaseException as error:
                with self.condition:
                    if self.failure is None:
                        self.failure = error
                    if self.cleanup_error is None and _uncertain_cleanup(error) is not None:
                        self.cleanup_error = error
                    self.entering = None
                    self.condition.notify_all()
                raise
            entered = True
            with self.condition:
                self.scopes[lane] = scope
                self.to_exit.add(lane)
                self.next_entry += 1
                self.entering = None
                self.condition.notify_all()
                while self.next_entry != self.width and self.failure is None:
                    if stopped():
                        self.abort()
                        break
                    self.condition.wait(.032)
                self._raise_aborted()
            yield
            with self.condition:
                self._raise_aborted()
        except BaseException as error:
            operation = error
            self.abort(error)
            raise
        finally:
            if entered:
                # A completed/failed forward does not retire asynchronous
                # device work. Drain under its actual mode before the exit
                # barrier, including when a sibling or Stop interrupted it.
                try:
                    drain()
                except BaseException as error:
                    with self.condition:
                        if self.cleanup_error is None:
                            self.cleanup_error = error
                    self.abort(error)
                with self.condition:
                    self.finished.add(lane)
                    self.condition.notify_all()
                    while (self.entering is not None
                           or self.next_entry != self.width and self.failure is None
                           or not set(self.scopes) <= self.finished
                           or self.to_exit and max(self.to_exit) != lane):
                        self.condition.wait(.032)
                retired = False
                try:
                    uncertain = self.cleanup_error or _uncertain_cleanup(self.failure)
                    if uncertain is not None:
                        # No mode can be popped after an uncertain drain or
                        # partial-entry retirement. Retain all entered TLS
                        # owners on their actual threads instead of restoring
                        # misleading global presence flags.
                        scope.quarantine(uncertain)
                    else:
                        suppressed = scope.__exit__(None if operation is None else type(operation), operation,
                            None if operation is None else operation.__traceback__)
                        if suppressed:
                            raise RuntimeError("Ultra native cohort scope cannot suppress an operation failure")
                        retired = True
                except BaseException as error:
                    with self.condition:
                        if self.cleanup_error is None:
                            self.cleanup_error = error
                    self.abort(error)
                    raise
                finally:
                    with self.condition:
                        if retired:
                            self.scopes.pop(lane, None)
                        self.to_exit.discard(lane)
                        self.condition.notify_all()


__all__ = ["OrderedUltraModeCohort", "UltraModeCohortCleanupError"]
