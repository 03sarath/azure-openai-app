"""Unit and integration tests for frontend/app.py proxy service."""

from __future__ import annotations

import importlib.util
import io
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from requests.exceptions import ConnectionError as RequestsConnectionError
from requests.exceptions import Timeout


def _load_frontend_module():
    frontend_path = Path(__file__).resolve().parents[1] / "frontend" / "app.py"
    spec = importlib.util.spec_from_file_location("frontend_app", frontend_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["frontend_app"] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def frontend_client():
    module = _load_frontend_module()
    app = module.create_app(backend_url="http://mock-backend:8000")
    app.config["TESTING"] = True
    with app.test_client() as client:
        yield client


def _mock_response(json_data: object, status_code: int = 200) -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.json.return_value = json_data
    return resp


def test_home_page_renders(frontend_client):
    resp = frontend_client.get("/")
    assert resp.status_code == 200
    assert b"Travel QnA" in resp.data


def test_proxy_routes_forward_responses(frontend_client):
    with patch("frontend_app.requests.get") as mock_get, patch(
        "frontend_app.requests.post"
    ) as mock_post, patch("frontend_app.requests.delete") as mock_delete:
        mock_get.side_effect = [
            _mock_response({"status": "ok", "document_count": 2}),
            _mock_response([{"file": "Paris.txt", "chunks": 1}]),
        ]
        assert frontend_client.get("/api/health").status_code == 200
        assert frontend_client.get("/api/documents").get_json()[0]["file"] == "Paris.txt"

        mock_post.side_effect = [
            _mock_response({"message": "Indexed", "chunks": 1}),
            _mock_response({"message": "Re-indexed", "chunks": 1}),
            _mock_response({"answer": "EUR 1200", "question": "Fee?"}),
            _mock_response({"message": "Chat history cleared"}),
        ]

        upload_resp = frontend_client.post(
            "/api/documents/add",
            data={"file": (io.BytesIO(b"hello"), "test.txt")},
            content_type="multipart/form-data",
        )
        assert upload_resp.status_code == 200
        assert frontend_client.post("/api/documents/reindex/test.txt").status_code == 200
        ask_resp = frontend_client.post("/api/ask", json={"question": "Fee?"})
        assert ask_resp.get_json()["answer"] == "EUR 1200"
        assert frontend_client.post("/api/history/clear").status_code == 200

        mock_delete.return_value = _mock_response({"message": "Deleted", "remaining": 1})
        assert frontend_client.delete("/api/documents/delete/test.txt").status_code == 200


def test_upload_without_file_returns_400(frontend_client):
    resp = frontend_client.post("/api/documents/add", data={})
    assert resp.status_code == 400
    assert "error" in resp.get_json()


def test_backend_unavailable_returns_503(frontend_client):
    with patch("frontend_app.requests.get", side_effect=RequestsConnectionError("down")), patch(
        "frontend_app.requests.post", side_effect=Timeout("slow")
    ), patch("frontend_app.requests.delete", side_effect=RequestsConnectionError("down")):
        assert frontend_client.get("/api/health").status_code == 503
        assert frontend_client.get("/api/documents").status_code == 503
        assert (
            frontend_client.post(
                "/api/documents/add",
                data={"file": (io.BytesIO(b"x"), "a.txt")},
                content_type="multipart/form-data",
            ).status_code
            == 503
        )
        assert frontend_client.delete("/api/documents/delete/a.txt").status_code == 503
        assert frontend_client.post("/api/documents/reindex/a.txt").status_code == 503
        assert frontend_client.post("/api/ask", json={"question": "Hi"}).status_code == 503
        assert frontend_client.post("/api/history/clear").status_code == 503
