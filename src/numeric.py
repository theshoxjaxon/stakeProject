"""Plain-Python numbers for database writes.

psycopg2 renders a numpy scalar through ``repr()``; under numpy >= 2 that is
``np.float64(2.52)``, which Postgres reads as a schema-qualified name
("schema np does not exist"). SQLite accepts it silently, so tests on the SQLite
shim can't catch it. Every value that comes out of numpy/scipy/pandas and is
written to a column goes through ``py_float`` first.
"""

from __future__ import annotations


def py_float(value: object) -> float | None:
    """float(value); None stays None."""
    return None if value is None else float(value)
