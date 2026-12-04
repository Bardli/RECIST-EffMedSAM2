"""Ensure repository root is importable when running pytest directly."""
from pathlib import Path
import sys

import pytest

REPO_ROOT = str(Path(__file__).resolve().parents[1])
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


@pytest.fixture
def parse_cli(monkeypatch):
    """Parse with the real entry point; stop before model execution."""
    def parse(module, argv):
        with monkeypatch.context() as m:
            m.setattr(module, "_run_inference", lambda args, **kwargs: args)
            return module.main(argv)
    return parse
