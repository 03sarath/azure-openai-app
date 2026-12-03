"""Unit and integration tests for backend/api.py."""

from __future__ import annotations

import importlib.util
import io
import sys
from pathlib import Path

import pytest


def _load_backend_module():
    backend_path = Path(__file__).resolve().parents[1] / "backend" / "api.py"
    spec = importlib.util.spec_from_file_location("backend_api", backend_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["backend_api"] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def backend_client(tmp_path: Path, sample_data_dir: Path, fake_embeddings, fake_llm):
    """Create an isolated Flask test client for the RAG backend."""
    module = _load_backend_module()
    vector_dir = tmp_path / "vector_store"
    app = module.create_app(
        data_dir=sample_data_dir,
        vector_store_dir=vector_dir,
        llm=fake_llm,
        embeddings=fake_embeddings,
    )
    app.config["TESTING"] = True
    with app.test_client() as client:
        yield client, sample_data_dir, vector_dir, module


def test_validate_azure_config_rejects_missing_or_invalid():
    module = _load_backend_module()
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        module.validate_azure_config(api_key="", endpoint="https://demo.openai.azure.com/")

    with pytest.raises(ValueError, match="AZURE_OPENAI_ENDPOINT"):
        module.validate_azure_config(api_key="real-key", endpoint="")

    with pytest.raises(ValueError, match="https://"):
        module.validate_azure_config(api_key="real-key", endpoint="http://insecure.example.com")

    # Valid config passes without raising
    module.validate_azure_config(api_key="real-key", endpoint="https://demo.openai.azure.com/")


def test_create_azure_clients_uses_env_vars(monkeypatch: pytest.MonkeyPatch):
    module = _load_backend_module()
    monkeypatch.setenv("OPENAI_API_KEY", "test-secret-key")
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://demo.openai.azure.com/")
    monkeypatch.setenv("AZURE_CHAT_DEPLOYMENT", "gpt-5-mini")
    monkeypatch.setenv("AZURE_EMBEDDING_DEPLOYMENT", "text-embedding-3-small")

    llm, embeddings = module.create_azure_clients()
    assert llm.deployment_name == "gpt-5-mini"
    assert llm.temperature == 1.0
    assert embeddings.deployment == "text-embedding-3-small"


def test_health_and_initial_documents(backend_client):
    client, _, vector_dir, _ = backend_client
    assert (vector_dir / "index.faiss").exists()

    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    health_data = health_resp.get_json()
    assert health_data["status"] == "ok"
    assert health_data["vector_store_loaded"] is True
    assert health_data["document_count"] == 2
    assert health_data["chat_history_length"] == 0

    docs_resp = client.get("/documents")
    assert docs_resp.status_code == 200
    docs = docs_resp.get_json()
    assert [d["file"] for d in docs] == ["Andaman.txt", "Paris.txt"]
    assert all(d["chunks"] >= 1 for d in docs)


def test_loads_existing_vector_store_from_disk(
    tmp_path: Path, sample_data_dir: Path, fake_embeddings, fake_llm
):
    module = _load_backend_module()
    vector_dir = tmp_path / "persisted_store"
    # First startup builds the store
    module.create_app(
        data_dir=sample_data_dir,
        vector_store_dir=vector_dir,
        llm=fake_llm,
        embeddings=fake_embeddings,
    )
    assert (vector_dir / "index.faiss").exists()

    # Second startup loads existing store from disk
    app2 = module.create_app(
        data_dir=sample_data_dir,
        vector_store_dir=vector_dir,
        llm=fake_llm,
        embeddings=fake_embeddings,
    )
    with app2.test_client() as client2:
        resp = client2.get("/health")
        assert resp.get_json()["document_count"] == 2


def test_ask_and_clear_history(backend_client):
    client, _, _, _ = backend_client

    # Empty or missing question returns 400
    assert client.post("/ask", json={"question": "   "}).status_code == 400
    assert client.post("/ask", data="not-json").status_code == 400

    # Valid question succeeds and records history
    resp = client.post("/ask", json={"question": "What is the Paris package fee?"})
    assert resp.status_code == 200
    payload = resp.get_json()
    assert payload["question"] == "What is the Paris package fee?"
    assert "Mock answer" in payload["answer"]

    assert client.get("/health").get_json()["chat_history_length"] == 2

    # Clear history resets memory
    clear_resp = client.post("/history/clear")
    assert clear_resp.status_code == 200
    assert client.get("/health").get_json()["chat_history_length"] == 0


def test_add_reindex_and_delete_documents(backend_client):
    client, sample_data_dir, _, _ = backend_client

    # Validation checks on upload
    assert client.post("/documents/add", data={}).status_code == 400
    bad_file = (io.BytesIO(b"hello"), "notes.pdf")
    assert client.post(
        "/documents/add", data={"file": bad_file}, content_type="multipart/form-data"
    ).status_code == 400

    # Upload new Kerala.txt (also verify path traversal characters are stripped safely)
    kerala_bytes = b"ENCHANTING KERALA\nMunnar tea gardens and Alleppey houseboat."
    add_resp = client.post(
        "/documents/add",
        data={"file": (io.BytesIO(kerala_bytes), "../Kerala.txt")},
        content_type="multipart/form-data",
    )
    assert add_resp.status_code == 200
    assert add_resp.get_json()["chunks"] >= 1
    assert (sample_data_dir / "Kerala.txt").exists()
    assert client.get("/health").get_json()["document_count"] == 3

    # Re-upload existing Kerala.txt (upsert flow)
    upsert_resp = client.post(
        "/documents/add",
        data={"file": (io.BytesIO(kerala_bytes + b"\nUpdated!"), "Kerala.txt")},
        content_type="multipart/form-data",
    )
    assert upsert_resp.status_code == 200
    assert client.get("/health").get_json()["document_count"] == 3

    # Re-index edited file on disk
    (sample_data_dir / "Paris.txt").write_text(
        "ROMANTIC PARIS UPDATED\nNew fee: EUR 1350.", encoding="utf-8"
    )
    reindex_resp = client.post("/documents/reindex/Paris.txt")
    assert reindex_resp.status_code == 200
    assert reindex_resp.get_json()["chunks"] >= 1

    # Re-index non-existent file returns 404
    assert client.post("/documents/reindex/Missing.txt").status_code == 404

    # Delete Kerala.txt
    del_resp = client.delete("/documents/delete/Kerala.txt")
    assert del_resp.status_code == 200
    assert del_resp.get_json()["remaining"] == 2
    assert not (sample_data_dir / "Kerala.txt").exists()

    # Delete missing file returns 404, invalid extension returns 400
    assert client.delete("/documents/delete/Missing.txt").status_code == 404
    assert client.delete("/documents/delete/bad.pdf").status_code == 400
    assert client.post("/documents/reindex/bad.pdf").status_code == 400

    # Delete Andaman.txt leaving only Paris.txt, then verify sole-document guard
    assert client.delete("/documents/delete/Andaman.txt").status_code == 200
    assert client.delete("/documents/delete/Paris.txt").status_code == 400


def test_empty_startup_and_ask_before_upload(tmp_path: Path, fake_embeddings, fake_llm):
    module = _load_backend_module()
    empty_data = tmp_path / "empty_data"
    empty_vec = tmp_path / "empty_vec"
    app = module.create_app(
        data_dir=empty_data,
        vector_store_dir=empty_vec,
        llm=fake_llm,
        embeddings=fake_embeddings,
    )
    app.config["TESTING"] = True
    with app.test_client() as client:
        assert client.get("/health").get_json()["vector_store_loaded"] is False
        assert client.get("/documents").get_json() == []
        assert client.post("/ask", json={"question": "Hello?"}).status_code == 503
        assert client.delete("/documents/delete/Any.txt").status_code == 404
