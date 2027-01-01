"""Low-volume process counters for Python model registration."""
import os
import sys
import time
from contextlib import contextmanager
from importlib.machinery import PathFinder, SourceFileLoader


def _io():
    if os.name == "nt":
        import ctypes
        counters = (ctypes.c_uint64 * 6)()
        if ctypes.windll.kernel32.GetProcessIoCounters(ctypes.c_void_p(-1), counters):
            return counters[0], counters[3]
    elif sys.platform.startswith("linux"):
        with open("/proc/self/io", encoding="ascii") as stream:
            info = dict(line.strip().split(": ") for line in stream)
            return int(info["syscr"]), int(info["rchar"])
    return None


def snapshot():
    try:
        io = _io()
    except (OSError, AttributeError, KeyError, ValueError):
        io = None
    return time.process_time(), io


def record(values, key, previous):
    cpu, io = snapshot()
    values[key + "_cpu_ms"] = round((cpu - previous[0]) * 1000, 3)
    if io and previous[1]:
        values[key + "_read_ops"] = io[0] - previous[1][0]
        values[key + "_read_bytes"] = io[1] - previous[1][1]
    return cpu, io


class _ObserveSDK:
    def __init__(self, values):
        self.values = values

    def find_spec(self, fullname, path=None, target=None):
        if fullname not in ("torch", "openai"):
            return None
        spec = PathFinder.find_spec(fullname, path, target)
        if spec and type(spec.loader) is SourceFileLoader:
            loader = spec.loader
            original = loader.exec_module

            def measured(module):
                del loader.exec_module
                start = time.perf_counter()
                try:
                    original(module)
                finally:
                    self.values[fullname + "_import_ms"] = round((time.perf_counter() - start) * 1000, 3)

            loader.exec_module = measured
        return spec


@contextmanager
def observe_sdk(values):
    observer = _ObserveSDK(values)
    if PathFinder not in sys.meta_path:
        yield
        return
    sys.meta_path.insert(sys.meta_path.index(PathFinder), observer)
    try:
        yield
    finally:
        sys.meta_path.remove(observer)
        for name in ("torch", "openai"):
            values[name + "_loaded"] = name in sys.modules
