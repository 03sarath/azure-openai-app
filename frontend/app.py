"""Frontend — thin Flask UI layer.

Serves the HTML page and proxies API calls to the backend service.
Contains zero RAG or AI logic — that all lives in `backend/api.py`.
"""

from __future__ import annotations

import os
from pathlib import Path

import requests
from flask import Flask, Response, jsonify, render_template, request
from requests.exceptions import ConnectionError as RequestsConnectionError
from requests.exceptions import RequestException, Timeout

DEFAULT_BACKEND_URL = "http://localhost:8000"
TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"


def backend_unavailable() -> tuple[Response, int]:
    """Return a clean 503 error when the backend cannot be reached."""
    return (
        jsonify({"error": "Backend is still starting up. Please wait a moment and refresh."}),
        503,
    )


def _forward_response(resp: requests.Response) -> tuple[Response, int]:
    """Safely parse JSON from backend response."""
    try:
        return jsonify(resp.json()), resp.status_code
    except ValueError:
        return jsonify({"error": "Invalid response from backend service."}), 502


def create_app(backend_url: str | None = None) -> Flask:
    """Create and configure the frontend Flask proxy application."""
    target_url = (backend_url or os.getenv("BACKEND_URL", DEFAULT_BACKEND_URL)).rstrip("/")
    flask_app = Flask(__name__, template_folder=str(TEMPLATES_DIR))
    _register_routes(flask_app, target_url)
    return flask_app


def _register_routes(flask_app: Flask, target_url: str) -> None:
    """Attach UI and proxy routes to the Flask app."""

    @flask_app.route("/")
    def home() -> str:
        return render_template("index.html")

    @flask_app.route("/api/health")
    def health() -> tuple[Response, int]:
        try:
            resp = requests.get(f"{target_url}/health", timeout=5)
            return _forward_response(resp)
        except (RequestsConnectionError, Timeout, RequestException):
            return backend_unavailable()

    @flask_app.route("/api/documents")
    def list_documents() -> tuple[Response, int]:
        try:
            resp = requests.get(f"{target_url}/documents", timeout=10)
            return _forward_response(resp)
        except (RequestsConnectionError, Timeout, RequestException):
            return backend_unavailable()

    @flask_app.route("/api/documents/add", methods=["POST"])
    def add_document() -> tuple[Response, int]:
        if "file" not in request.files:
            return jsonify({"error": "No file provided"}), 400
        uploaded = request.files["file"]
        if not uploaded.filename:
            return jsonify({"error": "No file selected"}), 400

        try:
            resp = requests.post(
                f"{target_url}/documents/add",
                files={"file": (uploaded.filename, uploaded.stream, uploaded.content_type)},
                timeout=60,
            )
            return _forward_response(resp)
        except (RequestsConnectionError, Timeout, RequestException):
            return backend_unavailable()

    @flask_app.route("/api/documents/delete/<filename>", methods=["DELETE"])
    def delete_document(filename: str) -> tuple[Response, int]:
        try:
            resp = requests.delete(f"{target_url}/documents/delete/{filename}", timeout=30)
            return _forward_response(resp)
        except (RequestsConnectionError, Timeout, RequestException):
            return backend_unavailable()

    @flask_app.route("/api/documents/reindex/<filename>", methods=["POST"])
    def reindex_document(filename: str) -> tuple[Response, int]:
        try:
            resp = requests.post(f"{target_url}/documents/reindex/{filename}", timeout=60)
            return _forward_response(resp)
        except (RequestsConnectionError, Timeout, RequestException):
            return backend_unavailable()

    @flask_app.route("/api/ask", methods=["POST"])
    def ask() -> tuple[Response, int]:
        try:
            resp = requests.post(
                f"{target_url}/ask",
                json=request.get_json(silent=True) or {},
                timeout=60,
            )
            return _forward_response(resp)
        except (RequestsConnectionError, Timeout, RequestException):
            return backend_unavailable()

    @flask_app.route("/api/history/clear", methods=["POST"])
    def clear_history() -> tuple[Response, int]:
        try:
            resp = requests.post(f"{target_url}/history/clear", timeout=5)
            return _forward_response(resp)
        except (RequestsConnectionError, Timeout, RequestException):
            return backend_unavailable()


if __name__ == "__main__":
    # Bind to 0.0.0.0 inside Docker container so host port 5000 maps cleanly
    host = os.getenv("FLASK_HOST", "0.0.0.0")  # nosec B104
    port = int(os.getenv("PORT", "5000"))
    application = create_app()
    application.run(host=host, port=port, debug=False)
