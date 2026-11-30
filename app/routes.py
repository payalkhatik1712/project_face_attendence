"""Flask pages and actions for registration, webcam attendance, reports, and analysis."""

import csv
import io
import re
from datetime import date, datetime
from pathlib import Path

from flask import (Blueprint, current_app, flash, redirect, render_template, request,
				   send_file, url_for)

from app.analysis import cluster_summary, create_charts, student_metrics
from app.db import execute, query
from app.face import capture_face_images, load_model, run_attendance_camera, train_lbph

bp = Blueprint("main", __name__)


def _scalar(sql: str, params: tuple = ()) -> int:
	rows = query(sql, params)
	return int(rows[0][0]) if rows else 0


@bp.get("/")
def dashboard():
	today = date.today().isoformat()
	students_count = _scalar("SELECT COUNT(*) FROM students")
	session = query("SELECT id FROM attendance_sessions WHERE session_date=?", (today,))
	present = _scalar("SELECT COUNT(*) FROM attendance WHERE attendance_date=?", (today,))
	eligible_today = _scalar("SELECT COUNT(*) FROM students WHERE substr(created_at,1,10)<=?", (today,)) if session else 0
	absent_today = max(eligible_today - present, 0) if session else 0
	metrics = student_metrics()
	measured = metrics.dropna(subset=["attendance_percentage"]) if not metrics.empty else metrics
	denominator = measured["sessions_eligible"].sum() if not measured.empty else 0
	overall = (100 * measured["present_count"].sum() / denominator) if denominator else 0
	low_count = int((metrics["category"] == "Low Attendance").sum()) if not metrics.empty else 0
	return render_template("dashboard.html", total_students=students_count, present_today=present,
						   absent_today=absent_today, overall=overall, low_count=low_count,
						   session_started=bool(session), today=today)


@bp.route("/students/register", methods=["GET", "POST"])
def register_student():
	if request.method == "POST":
		student_id = request.form.get("student_id", "").strip()
		name = request.form.get("name", "").strip()
		department = request.form.get("department", "").strip()
		email = request.form.get("email", "").strip() or None
		if not re.fullmatch(r"[A-Za-z0-9_-]{1,30}", student_id):
			flash("Student ID must be 1–30 letters, numbers, underscores, or hyphens.", "error")
		elif not name or len(name) > 100 or not department or len(department) > 100:
			flash("Name and department are required (maximum 100 characters).", "error")
		elif email and (len(email) > 150 or "@" not in email):
			flash("Enter a valid email address or leave it blank.", "error")
		else:
			try:
				execute("INSERT INTO students(student_id,name,department,email) VALUES(?,?,?,?)",
						(student_id, name, department, email))
				flash(f"Student {name} was registered. Next, capture their face images.", "success")
				return redirect(url_for("main.capture_faces", student_id=student_id))
			except Exception as error:
				if "UNIQUE constraint failed" in str(error):
					flash("That student ID is already registered.", "error")
				else:
					current_app.logger.exception("Student registration failed")
					flash("Could not save the student. Check the application log.", "error")
	return render_template("register.html")


@bp.route("/students/<student_id>/capture", methods=["GET", "POST"])
def capture_faces(student_id: str):
	student = query("SELECT * FROM students WHERE student_id=?", (student_id,))
	if not student:
		flash("Student not found. Register the student first.", "error")
		return redirect(url_for("main.students"))
	saved_count = _scalar("SELECT COUNT(*) FROM face_samples WHERE student_id=?", (student_id,))
	if request.method == "POST":
		try:
			count = max(5, min(int(request.form.get("count", 10)), 30))
			folder = Path(current_app.config["FACE_DATASET"]) / student_id
			paths = capture_face_images(student_id, folder, count)
			for path in paths:
				relative = path.relative_to(current_app.config["PROJECT_ROOT"]).as_posix()
				execute("INSERT OR IGNORE INTO face_samples(student_id,image_path) VALUES(?,?)", (student_id, relative))
			if paths:
				flash(f"Captured {len(paths)} face images. Press Train model before marking attendance.", "success")
			else:
				flash("No images were captured. In the camera window, face the camera and press Space; Q quits.", "error")
			return redirect(url_for("main.capture_faces", student_id=student_id))
		except (ValueError, RuntimeError) as error:
			flash(str(error), "error")
		except Exception:
			current_app.logger.exception("Face capture failed")
			flash("Face capture failed unexpectedly. Check camera permission and the terminal log.", "error")
	return render_template("capture.html", student=student[0], saved_count=saved_count)


@bp.post("/train-model")
def train_model():
	try:
		total = train_lbph(Path(current_app.config["FACE_DATASET"]), Path(current_app.config["MODEL_DIR"]))
		flash(f"LBPH model trained using {total} captured images.", "success")
	except (RuntimeError, OSError) as error:
		flash(str(error), "error")
	except Exception:
		current_app.logger.exception("Model training failed")
		flash("Model training failed. Check the terminal log.", "error")
	return redirect(request.referrer or url_for("main.attendance"))


@bp.route("/attendance/mark", methods=["GET", "POST"])
def attendance():
	today = date.today().isoformat()
	if request.method == "POST":
		try:
			recognizer, labels = load_model(Path(current_app.config["MODEL_DIR"]))
			session = {}

			def start_session() -> None:
				execute("INSERT OR IGNORE INTO attendance_sessions(session_date,label) VALUES(?,?)",
						(today, "Daily attendance"))
				session["id"] = query("SELECT id FROM attendance_sessions WHERE session_date=?", (today,))[0]["id"]

			def mark_student(student_id: str) -> str:
				person = query("SELECT name FROM students WHERE student_id=?", (student_id,))
				if not person:
					return "Unregistered"
				cursor = execute("INSERT OR IGNORE INTO attendance(student_id,session_id,attendance_date,attendance_time,status) "
								 "VALUES(?,?,?,?, 'Present')",
								 (student_id, session["id"], today, datetime.now().strftime("%H:%M:%S")))
				result = "Marked present" if cursor.rowcount else "Already marked today"
				return f"{person[0]['name']} · {result}"

			marked = run_attendance_camera(recognizer, labels, mark_student, on_started=start_session)
			flash(f"Camera session finished. Recognized {len(set(marked))} registered student(s).", "success")
		except (RuntimeError, OSError) as error:
			flash(str(error), "error")
		except Exception:
			current_app.logger.exception("Attendance session failed")
			flash("Attendance session failed. Check the terminal log for details.", "error")
		return redirect(url_for("main.records"))
	model_ready = (Path(current_app.config["MODEL_DIR"]) / "lbph_model.yml").exists()
	return render_template("attendance.html", model_ready=model_ready, today=today)


@bp.get("/attendance/records")
def records():
	rows = query("SELECT a.attendance_date,a.attendance_time,a.status,s.student_id,s.name,s.department "
				 "FROM attendance a JOIN students s USING(student_id) ORDER BY a.attendance_date DESC,a.attendance_time DESC")
	return render_template("records.html", records=rows)


@bp.get("/students")
def students():
	rows = query("SELECT s.*, (SELECT COUNT(*) FROM face_samples f WHERE f.student_id=s.student_id) AS image_count "
				 "FROM students s ORDER BY s.name")
	return render_template("students.html", students=rows)


@bp.get("/analysis")
def analysis():
	metrics = student_metrics()
	clusters = cluster_summary(metrics)
	generated = create_charts(Path(current_app.config["CHART_DIR"]))
	low = metrics[metrics["category"] == "Low Attendance"].to_dict("records") if not metrics.empty else []
	total_sessions = _scalar("SELECT COUNT(*) FROM attendance_sessions")
	return render_template("analysis.html", metrics=metrics.to_dict("records"), charts=generated,
						   low_students=low, total_sessions=total_sessions, clusters=clusters)


@bp.get("/visualizations")
def visualizations():
	generated = create_charts(Path(current_app.config["CHART_DIR"]))
	total_sessions = _scalar("SELECT COUNT(*) FROM attendance_sessions")
	return render_template("visualizations.html", charts=generated, total_sessions=total_sessions)


@bp.get("/charts/<path:filename>")
def chart(filename: str):
	if Path(filename).name != filename or not filename.endswith(".png"):
		return "Not found", 404
	path = Path(current_app.config["CHART_DIR"]) / filename
	if not path.is_file():
		return "Chart not found yet. Open Attendance Analysis to generate charts.", 404
	return send_file(path, mimetype="image/png")


@bp.get("/attendance/export.csv")
def export_csv():
	"""Export each student/session combination, deriving absence only for held sessions."""
	sessions = query("SELECT id,session_date FROM attendance_sessions ORDER BY session_date")
	people = query("SELECT student_id,name,department,substr(created_at,1,10) AS enrolled_on FROM students ORDER BY student_id")
	attendance_rows = query("SELECT student_id,attendance_date,attendance_time FROM attendance")
	present = {(row["student_id"], row["attendance_date"]): row["attendance_time"] for row in attendance_rows}
	output = io.StringIO()
	writer = csv.writer(output)
	writer.writerow(["student_id", "name", "department", "date", "time", "status"])
	for session in sessions:
		for person in people:
			if person["enrolled_on"] > session["session_date"]:
				continue
			time = present.get((person["student_id"], session["session_date"]))
			writer.writerow([person["student_id"], person["name"], person["department"], session["session_date"],
							 time or "", "Present" if time else "Absent"])
	output.seek(0)
	export_path = Path(current_app.config["EXPORT_DIR"]) / "attendance_report.csv"
	export_path.write_text(output.getvalue(), encoding="utf-8-sig")
	return send_file(export_path, mimetype="text/csv", as_attachment=True, download_name="attendance_report.csv")
