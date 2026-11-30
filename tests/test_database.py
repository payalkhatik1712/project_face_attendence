"""Database constraint tests; no webcam or sample records are required."""

import sqlite3
import tempfile
import unittest
from pathlib import Path

from app.db import init_db


class DatabaseTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.database = str(Path(self.temp_dir.name) / "test.db")
        init_db(self.database)
        self.connection = sqlite3.connect(self.database)
        self.connection.execute("PRAGMA foreign_keys=ON")

    def tearDown(self):
        self.connection.close()
        self.temp_dir.cleanup()

    def test_tables_exist(self):
        tables = {row[0] for row in self.connection.execute(
            "SELECT name FROM sqlite_master WHERE type='table'")}
        self.assertTrue({"students", "face_samples", "attendance_sessions", "attendance"}.issubset(tables))

    def test_duplicate_daily_attendance_is_rejected(self):
        self.connection.execute("INSERT INTO students(student_id,name,department) VALUES('S1','Test Student','DS')")
        session_id = self.connection.execute(
            "INSERT INTO attendance_sessions(session_date) VALUES('2026-01-01')").lastrowid
        values = ("S1", session_id, "2026-01-01", "09:00:00", "Present")
        self.connection.execute("INSERT INTO attendance(student_id,session_id,attendance_date,attendance_time,status) VALUES(?,?,?,?,?)", values)
        with self.assertRaises(sqlite3.IntegrityError):
            self.connection.execute("INSERT INTO attendance(student_id,session_id,attendance_date,attendance_time,status) VALUES(?,?,?,?,?)", values)

    def test_foreign_keys_are_enforced(self):
        with self.assertRaises(sqlite3.IntegrityError):
            self.connection.execute("INSERT INTO face_samples(student_id,image_path) VALUES('missing','face.png')")


if __name__ == "__main__":
    unittest.main()
