"""Flask application factory for the attendance project."""

import os
from pathlib import Path

from flask import Flask

from app.db import close_db, init_db

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def create_app() -> Flask:
    app = Flask(__name__)
    app.config["SECRET_KEY"] = os.environ.get("FLASK_SECRET_KEY", "local-development-key-change-me")
    app.config["PROJECT_ROOT"] = PROJECT_ROOT
    app.config["DATABASE"] = os.environ.get("ATTENDANCE_DB", str(PROJECT_ROOT / "database" / "attendance.db"))
    app.config["FACE_DATASET"] = PROJECT_ROOT / "dataset" / "face_images"
    app.config["MODEL_DIR"] = PROJECT_ROOT / "models"
    app.config["CHART_DIR"] = PROJECT_ROOT / "reports" / "charts"
    app.config["EXPORT_DIR"] = PROJECT_ROOT / "reports" / "exports"

    for key in ("FACE_DATASET", "MODEL_DIR", "CHART_DIR", "EXPORT_DIR"):
        Path(app.config[key]).mkdir(parents=True, exist_ok=True)
    Path(app.config["DATABASE"]).parent.mkdir(parents=True, exist_ok=True)

    init_db(app.config["DATABASE"])
    app.teardown_appcontext(close_db)

    from app.routes import bp

    app.register_blueprint(bp)
    return app
