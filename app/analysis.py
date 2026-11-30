"""Clean real attendance data, calculate metrics, and generate charts."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from app.db import query

sns.set_theme(style="whitegrid", palette="muted")


def attendance_frame() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return cleaned present records and held session dates from SQLite."""
    records = pd.DataFrame([dict(row) for row in query(
        "SELECT a.student_id, s.name, s.department, a.attendance_date, a.attendance_time, a.status "
        "FROM attendance a JOIN students s USING(student_id) ORDER BY a.attendance_date, a.attendance_time"
    )], columns=["student_id", "name", "department", "attendance_date", "attendance_time", "status"])
    sessions = pd.DataFrame([dict(row) for row in query(
        "SELECT session_date FROM attendance_sessions ORDER BY session_date"
    )], columns=["session_date"])
    if not records.empty:
        records["attendance_date"] = pd.to_datetime(records["attendance_date"], errors="coerce")
        records["attendance_time"] = records["attendance_time"].fillna("").astype(str).str.strip()
        records["status"] = records["status"].fillna("Present").astype(str).str.strip().str.title()
        records = records.dropna(subset=["student_id", "attendance_date"])
        records = records.drop_duplicates(subset=["student_id", "attendance_date"], keep="last")
    if not sessions.empty:
        sessions["session_date"] = pd.to_datetime(sessions["session_date"], errors="coerce")
        sessions = sessions.dropna(subset=["session_date"]).drop_duplicates(subset=["session_date"])
    return records, sessions


def student_metrics() -> pd.DataFrame:
    """Calculate session-based attendance percentages for currently registered students."""
    records, sessions = attendance_frame()
    students = pd.DataFrame([dict(row) for row in query(
        "SELECT student_id, name, department, substr(created_at,1,10) AS enrolled_on FROM students ORDER BY name"
    )])
    columns = ["student_id", "name", "department", "sessions_eligible", "present_count", "absence_count",
               "attendance_percentage", "category"]
    if students.empty:
        return pd.DataFrame(columns=columns)
    students["enrolled_on"] = pd.to_datetime(students["enrolled_on"], errors="coerce")
    session_dates = sessions["session_date"].tolist() if not sessions.empty else []
    record_counts = records.groupby("student_id").size().to_dict() if not records.empty else {}
    rows = []
    for student in students.to_dict("records"):
        start = student["enrolled_on"]
        eligible = sum(1 for day in session_dates if pd.notna(start) and day >= start)
        present = min(int(record_counts.get(student["student_id"], 0)), eligible)
        absent = max(eligible - present, 0)
        percentage = (100 * present / eligible) if eligible else None
        if percentage is None:
            category = "Insufficient data"
        elif percentage >= 75:
            category = "Regular"
        elif percentage >= 50:
            category = "Irregular"
        else:
            category = "Low Attendance"
        rows.append({"student_id": student["student_id"], "name": student["name"],
                     "department": student["department"], "sessions_eligible": eligible,
                     "present_count": present, "absence_count": absent,
                     "attendance_percentage": percentage, "category": category})
    return pd.DataFrame(rows, columns=columns)


def cluster_summary(metrics: pd.DataFrame | None = None) -> dict:
    """Return exploratory K-Means assignments and a silhouette score when valid."""
    metrics = student_metrics() if metrics is None else metrics
    measured = metrics.dropna(subset=["attendance_percentage"]) if not metrics.empty else metrics
    result = {"ready": False, "sample_count": len(measured), "cluster_count": 0,
              "silhouette": None, "labels": []}
    if len(measured) < 3:
        return result
    features = measured[["attendance_percentage", "absence_count"]].astype(float)
    unique_count = len(features.drop_duplicates())
    cluster_count = min(3, unique_count, len(features) - 1)
    if cluster_count < 2:
        return result
    scaled = StandardScaler().fit_transform(features)
    labels = KMeans(n_clusters=cluster_count, random_state=42, n_init=10).fit_predict(scaled)
    result.update({"ready": True, "cluster_count": cluster_count,
                   "silhouette": float(silhouette_score(scaled, labels)),
                   "labels": labels.tolist()})
    return result


def create_charts(chart_dir: Path) -> list[str]:
    """Build visualizations from actual saved sessions/attendance only."""
    chart_dir.mkdir(parents=True, exist_ok=True)
    records, _sessions = attendance_frame()
    metrics = student_metrics()
    cluster_result = cluster_summary(metrics)
    generated: list[str] = []

    def save(fig, filename: str) -> None:
        fig.tight_layout()
        fig.savefig(chart_dir / filename, dpi=140, bbox_inches="tight")
        plt.close(fig)
        generated.append(filename)

    if records.empty:
        return generated

    # Daily, weekly, and monthly trends all originate from recorded Present entries.
    daily = records.set_index("attendance_date").resample("D").size()
    full_dates = pd.date_range(daily.index.min() - pd.Timedelta(days=1),
                               daily.index.max() + pd.Timedelta(days=1), freq="D")
    daily = daily.reindex(full_dates, fill_value=0)
    fig, ax = plt.subplots(figsize=(9, 4))
    daily.plot(ax=ax, marker="o", color="#3977d5")
    ax.set(title="Daily attendance", xlabel="Date", ylabel="Students present")
    save(fig, "daily_attendance.png")

    for frequency, title, filename in [("W", "Weekly attendance", "weekly_attendance.png"),
                                        ("MS", "Monthly attendance", "monthly_attendance.png")]:
        counts = records.set_index("attendance_date").resample(frequency).size()
        fig, ax = plt.subplots(figsize=(9, 4))
        counts.plot(kind="bar", ax=ax, color="#35a888")
        ax.set(title=title, xlabel="Period", ylabel="Present records")
        save(fig, filename)

    measured = metrics.dropna(subset=["attendance_percentage"])
    if not measured.empty:
        fig, ax = plt.subplots(figsize=(9, max(4, len(measured) * 0.35)))
        sns.barplot(data=measured, x="attendance_percentage", y="name", hue="category", legend=False, ax=ax)
        ax.set(title="Student attendance percentage", xlabel="Attendance (%)", ylabel="Student")
        ax.set_xlim(0, 100)
        save(fig, "student_attendance_percentage.png")

        absent = int(measured["absence_count"].sum())
        present = int(measured["present_count"].sum())
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.pie([present, absent], labels=["Present", "Absent"], autopct="%1.1f%%",
               colors=["#35a888", "#e28b73"], startangle=90)
        ax.set_title("Present vs absent session counts")
        save(fig, "present_vs_absent.png")

        categories = measured["category"].value_counts()
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.barplot(x=categories.index, y=categories.values, ax=ax, color="#6089d8")
        ax.set(title="Attendance categories", xlabel="Category", ylabel="Students")
        save(fig, "attendance_categories.png")

        # K-Means is descriptive only; no accuracy score is claimed for clustering.
        features = measured[["attendance_percentage", "absence_count"]].astype(float)
        if cluster_result["ready"]:
            fig, ax = plt.subplots(figsize=(7, 5))
            sns.scatterplot(x=features["attendance_percentage"], y=features["absence_count"],
                            hue=pd.Series(cluster_result["labels"], index=features.index).astype(str),
                            palette="Set2", s=90, ax=ax)
            ax.set(title="K-Means attendance groups (exploratory)", xlabel="Attendance (%)", ylabel="Absence frequency")
            save(fig, "kmeans_clusters.png")
    return generated
