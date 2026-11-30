"""Attendance metrics tests using isolated test fixtures, never project attendance data."""

import unittest
import tempfile
from pathlib import Path

import pandas as pd

from app.analysis import cluster_summary, create_charts, student_metrics
from app.db import execute

from tests_helpers import isolated_test_app


class AnalysisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.context = isolated_test_app()
        cls.app = cls.context.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls.context.__exit__(None, None, None)

    def setUp(self):
        with self.app.app_context():
            execute("DELETE FROM attendance")
            execute("DELETE FROM attendance_sessions")
            execute("DELETE FROM students")
            execute("INSERT INTO students(student_id,name,department,created_at) VALUES(?,?,?,?)",
                    ("TEST-1", "Fixture Student", "Test Department", "2020-01-01 09:00:00"))
            execute("INSERT INTO attendance_sessions(session_date,label) VALUES(?,?)", ("2020-01-01", "Fixture 1"))
            execute("INSERT INTO attendance_sessions(session_date,label) VALUES(?,?)", ("2020-01-02", "Fixture 2"))
            session_id = execute("SELECT id FROM attendance_sessions WHERE session_date='2020-01-01'").fetchone()[0]
            execute("INSERT INTO attendance(student_id,session_id,attendance_date,attendance_time,status) "
                    "VALUES(?,?,?,?,?)", ("TEST-1", session_id, "2020-01-01", "09:00:00", "Present"))

    def test_metrics_use_held_sessions_and_derive_absence(self):
        with self.app.app_context():
            result = student_metrics().iloc[0]
        self.assertEqual(result["sessions_eligible"], 2)
        self.assertEqual(result["present_count"], 1)
        self.assertEqual(result["absence_count"], 1)
        self.assertEqual(result["attendance_percentage"], 50.0)
        self.assertEqual(result["category"], "Irregular")

    def test_charts_are_generated_from_saved_records(self):
        with tempfile.TemporaryDirectory() as chart_dir, self.app.app_context():
            generated = create_charts(Path(chart_dir))
        self.assertIn("daily_attendance.png", generated)
        self.assertIn("weekly_attendance.png", generated)
        self.assertIn("monthly_attendance.png", generated)
        self.assertIn("student_attendance_percentage.png", generated)

    def test_kmeans_reports_silhouette_only_for_varied_samples(self):
        metrics = pd.DataFrame({
            "attendance_percentage": [100.0, 50.0, 0.0],
            "absence_count": [0, 1, 2],
        })
        result = cluster_summary(metrics)
        self.assertTrue(result["ready"])
        self.assertEqual(result["sample_count"], 3)
        self.assertGreaterEqual(result["cluster_count"], 2)
        self.assertIsNotNone(result["silhouette"])


if __name__ == "__main__":
    unittest.main()
