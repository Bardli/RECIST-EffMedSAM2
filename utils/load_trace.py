"""Diagnostic only. Linux main-process RSS snapshots; weak refs do not keep labels alive."""
import os
import resource
import time
import weakref


class LoadTrace:
    def __init__(self, origin):
        self.origin = origin
        self.refs = {}
        self.events = []
        self.page = os.sysconf('SC_PAGE_SIZE')
    def mark(self, name, **arrays):
        info = {}
        for key, a in arrays.items():
            if a is not None:
                self.refs[key] = weakref.ref(a)
                info[key] = {'dtype':str(a.dtype), 'shape':list(a.shape), 'nbytes':int(a.nbytes)}
        with open('/proc/self/statm') as f:
            rss = int(f.read().split()[1]) * self.page / 2**20
        self.events.append(dict(step=name,seconds=time.monotonic()-self.origin,rss_MiB=rss,
                  high_water_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                  dense_alive={k:ref() is not None for k,ref in self.refs.items()},arrays=info))
