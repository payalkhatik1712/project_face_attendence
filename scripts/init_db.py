"""Create the SQLite database tables without starting the web server."""

import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))

from app.db import init_db

database = root / "database" / "attendance.db"
init_db(str(database))
print(f"Database is ready: {database}")
