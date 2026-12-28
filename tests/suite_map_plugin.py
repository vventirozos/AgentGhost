"""Notes which functions of the project each test file really runs; `scripts/quick_tests.py` picks tests by it.

Loaded by `scripts/run_suite.py` (``-p tests.suite_map_plugin``), silent without ``GHOST_SUITE_MAP`` (a folder: one file per
worker). It uses `sys.monitoring` (Python 3.12+; nothing is noted before that): a function reports its first call and is
then switched off until the next test file, so the cost is a few seconds over the whole suite."""
import json
import os
import sys
from pathlib import Path

import pytest

ROOT = str(Path(__file__).resolve().parents[1]) + os.sep
TOOL = 4                                            # an id no debugger, coverage tool or profiler reserves
WATCHED = ("src" + os.sep, "interface" + os.sep, "scripts" + os.sep)


def function_of(path: str, qualname: str):
    """``src/x.py::Class.method`` for code of the project (what is nested counts for its outer function), else None."""
    if not path.startswith(ROOT):
        return None
    rel = path[len(ROOT):]
    return f"{rel}::{qualname.split('.<locals>')[0]}" if rel.startswith(WATCHED) else None


class Recorder:
    def __init__(self, folder):
        self.folder, self.ran, self.now = Path(folder), {}, None
        mon = sys.monitoring
        mon.use_tool_id(TOOL, "ghost-suite-map")
        mon.register_callback(TOOL, mon.events.PY_START, self._started)
        mon.set_events(TOOL, mon.events.PY_START)

    def _started(self, code, _offset):
        if self.now is not None and (key := function_of(code.co_filename, code.co_qualname)):
            self.now.add(key)
        return sys.monitoring.DISABLE

    @pytest.hookimpl(wrapper=True, tryfirst=True)
    def pytest_runtest_protocol(self, item):
        mine = self.ran.setdefault(item.nodeid.split("::", 1)[0], set())
        if mine is not self.now:
            self.now = mine
            sys.monitoring.restart_events()
        return (yield)

    def pytest_sessionfinish(self):
        sys.monitoring.set_events(TOOL, 0)
        sys.monitoring.free_tool_id(TOOL)
        if self.ran:
            self.folder.mkdir(parents=True, exist_ok=True)
            (self.folder / f"{os.environ.get('PYTEST_XDIST_WORKER', 'main')}-{os.getpid()}.json").write_text(
                json.dumps({f: sorted(r) for f, r in self.ran.items()}))


def pytest_configure(config):
    folder = os.environ.get("GHOST_SUITE_MAP")
    if folder and hasattr(sys, "monitoring") and sys.monitoring.get_tool(TOOL) is None:
        config.pluginmanager.register(Recorder(folder), "ghost-suite-map")
