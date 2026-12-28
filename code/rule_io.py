"""Load the shared rule I/O module when running scripts directly from code/.

Git may check out symbolic links as plain text on Windows. Load by absolute
path so solver subprocesses work from any working directory.
"""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys

_source = Path(__file__).resolve().parents[1] / "tools" / "rule_io.py"
_spec = spec_from_file_location(__name__, _source)
_module = module_from_spec(_spec)
sys.modules[__name__] = _module
_spec.loader.exec_module(_module)
