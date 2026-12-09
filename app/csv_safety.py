"""Shared CSV cell sanitization helpers to neutralize spreadsheet formula injection (CWE-1236).

Standard-library only so this module can be imported cleanly by ``app/server.py``,
``app/similarity.py``, and ``app/wsl_worker.py`` (including standalone script
execution under WSL2) without adding third-party dependencies.
"""

from __future__ import annotations

import numbers
import re
from collections.abc import Iterable
from typing import Any

FORMULA_LEADING_CHARS = ("=", "+", "-", "@", "\t", "\r")
FORMULA_STRIPPED_CHARS = ("=", "+", "-", "@")
_NUMERIC_STR_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")


def _is_numeric_string(text: str) -> bool:
    """Return True if *text* is a plain finite numeric string (e.g. ``'-1.23'``)."""
    return bool(_NUMERIC_STR_RE.match(text))


def needs_csv_sanitization(text: str) -> bool:
    """Return True if *text* could be interpreted as a spreadsheet formula."""
    if not text or _is_numeric_string(text):
        return False
    if text[0] in FORMULA_LEADING_CHARS:
        return True
    stripped = text.lstrip()
    return bool(stripped) and stripped[0] in FORMULA_STRIPPED_CHARS


def sanitize_csv_cell(value: Any) -> Any:
    """Neutralize formula-prefixed text cells while preserving numbers and numeric strings.

    Numeric types (``int``, ``float``, ``bool``, ``np.integer``, ``np.floating`` via
    ``numbers.Real``) and valid numeric strings (such as ``"-1.23"``) are returned
    untouched. Any other string starting with ``=``, ``+``, ``-``, ``@``, ``\\t``,
    or ``\\r`` (or whose first non-whitespace character is in ``=``, ``+``, ``-``,
    ``@``) is prefixed with a single quote (``'``).
    """
    if value is None:
        return ""
    if isinstance(value, (bool, int, float, numbers.Real)):
        return value
    text = value if isinstance(value, str) else str(value)
    if needs_csv_sanitization(text):
        return f"'{text}"
    return text


def sanitize_csv_row(row: Iterable[Any]) -> list[Any]:
    """Return a new list with ``sanitize_csv_cell`` applied to each element."""
    return [sanitize_csv_cell(cell) for cell in row]


def unsanitize_csv_cell(value: str) -> str:
    """Reverse ``sanitize_csv_cell`` for a single leading quote added before a formula prefix.

    Used when reading back internally exported library CSV indices so molecule
    names and SMILES stay clean in memory and are not double-prefixed if
    re-exported.
    """
    if value.startswith("'") and needs_csv_sanitization(value[1:]):
        return value[1:]
    return value
