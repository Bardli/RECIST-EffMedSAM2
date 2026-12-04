"""CPU diagnostic wall timers. Independent of RSS sampling and the 4-phase contract."""
from contextlib import contextmanager, nullcontext
from time import perf_counter_ns


class StageTimers:
    def __init__(self, enabled, clock=perf_counter_ns):
        self.enabled = enabled
        self._clock = clock
        self._ns = {}
        self._calls = {}

    def stage(self, name):
        return self._measure(name) if self.enabled else nullcontext()

    @contextmanager
    def _measure(self, name):
        start = self._clock()
        try:
            yield
        finally:
            self._ns[name] = self._ns.get(name, 0) + self._clock() - start
            self._calls[name] = self._calls.get(name, 0) + 1

    def call(self, name, func, /, *args, **kwargs):
        with self.stage(name):
            return func(*args, **kwargs)

    def writer(self, factory, **kwargs):
        if not self.enabled:
            return factory(**kwargs)
        timers = self
        class TimedWriterContext:
            def __enter__(self):
                with timers.stage("writer_setup"):
                    self.inner = factory(**kwargs)
                    return self.inner.__enter__()
            def __exit__(self, *exc):
                with timers.stage("writer_close"):
                    return self.inner.__exit__(*exc)
        return TimedWriterContext()

    def report(self):
        return {k: {"seconds": ns / 1e9, "calls": self._calls[k]}
                for k, ns in self._ns.items()}
