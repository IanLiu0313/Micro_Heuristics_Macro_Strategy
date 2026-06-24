"""Ensure the project root is importable as `src.*` regardless of pytest's
import mode or the invocation directory."""
import os
import sys

_ROOT = os.path.dirname(os.path.abspath(__file__))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
