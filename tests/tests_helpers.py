"""Shared helpers for isolated Flask test apps."""

import os
import tempfile
from contextlib import contextmanager
from pathlib import Path

from app import create_app


@contextmanager
def isolated_test_app():
    temp_dir = tempfile.TemporaryDirectory()
    database = str(Path(temp_dir.name) / "isolated-test.db")
    previous = os.environ.get("ATTENDANCE_DB")
    os.environ["ATTENDANCE_DB"] = database
    try:
        app = create_app()
    finally:
        if previous is None:
            os.environ.pop("ATTENDANCE_DB", None)
        else:
            os.environ["ATTENDANCE_DB"] = previous
    try:
        yield app
    finally:
        temp_dir.cleanup()
