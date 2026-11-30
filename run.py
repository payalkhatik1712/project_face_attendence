"""Start the local Flask attendance application."""

import os

from app import create_app

app = create_app()

if __name__ == "__main__":
    # Keep the application on localhost; do not expose biometric data publicly.
    # A single-threaded server keeps OpenCV's macOS camera window on the main thread.
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="127.0.0.1", port=port, debug=False, threaded=False, use_reloader=False)
