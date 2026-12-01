"""Compatibility import for the relocated PIMD checkpoint implementation."""

import sys

from .pimd import checkpoint as _checkpoint

# Legacy fault injection patches the same globals used by checkpoint restore.
sys.modules[__name__] = _checkpoint
