"""Flask route smoke tests using an isolated temporary database."""

import os
import tempfile
import unittest
from pathlib import Path

from app import create_app
from app.db import execute


class WebRouteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp_dir = tempfile.TemporaryDirectory()
        cls.database = str(Path(cls.temp_dir.name) / "web-test.db")
        previous = os.environ.get("ATTENDANCE_DB")
        os.environ["ATTENDANCE_DB"] = cls.database
        cls.app = create_app()
        if previous is None:
            os.environ.pop("ATTENDANCE_DB", None)
        else:
            os.environ["ATTENDANCE_DB"] = previous
        cls.app.config.update(TESTING=True, SECRET_KEY="test-key")

    @classmethod
    def tearDownClass(cls):
        cls.temp_dir.cleanup()

    def setUp(self):
        with self.app.app_context():
            execute("DELETE FROM attendance")
            execute("DELETE FROM face_samples")
            execute("DELETE FROM attendance_sessions")
            execute("DELETE FROM students")
        self.client = self.app.test_client()

    def test_main_pages_load_without_camera_data(self):
        for path in ("/", "/students", "/attendance/mark", "/attendance/records", "/analysis", "/visualizations"):
            with self.subTest(path=path):
                response = self.client.get(path)
                self.assertEqual(response.status_code, 200)

    def test_registration_saves_student_and_redirects_to_capture(self):
        response = self.client.post("/students/register", data={
            "student_id": "DS_01", "name": "Example Student", "department": "Data Science"
        })
        self.assertEqual(response.status_code, 302)
        self.assertIn("/students/DS_01/capture", response.headers["Location"])
        self.assertEqual(self.client.get("/students").status_code, 200)

    def test_duplicate_student_id_is_reported_without_server_error(self):
        data = {"student_id": "DS_02", "name": "Student", "department": "Data Science"}
        self.client.post("/students/register", data=data)
        response = self.client.post("/students/register", data=data, follow_redirects=True)
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"already registered", response.data)


if __name__ == "__main__":
    unittest.main()
