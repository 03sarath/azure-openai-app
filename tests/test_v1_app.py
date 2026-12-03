"""Unit and integration tests for v1-single-flask-app/app.py."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest


def _load_v1_module():
    v1_path = Path(__file__).resolve().parents[1] / "v1-single-flask-app" / "app.py"
    spec = importlib.util.spec_from_file_location("v1_flask_app", v1_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["v1_flask_app"] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def v1_client(sample_data_dir: Path, fake_embeddings, fake_llm):
    module = _load_v1_module()
    app = module.create_app(
        data_dir=sample_data_dir,
        llm=fake_llm,
        embeddings=fake_embeddings,
    )
    app.config["TESTING"] = True
    with app.test_client() as client:
        yield client


def test_v1_home_and_ask_flow(v1_client):
    home_resp = v1_client.get("/")
    assert home_resp.status_code == 200
    assert b"Azure OpenAI QnA Chat" in home_resp.data

    # Missing question returns 400
    assert v1_client.post("/ask", json={}).status_code == 400
    assert v1_client.post("/ask", json={"question": "  "}).status_code == 400

    # Valid question returns answer + source snippets
    resp = v1_client.post("/ask", json={"question": "Tell me about Andaman"})
    assert resp.status_code == 200
    data = resp.get_json()
    assert "Mock answer" in data["answer"]
    assert isinstance(data["sources"], list)
    assert len(data["sources"]) >= 1

    # Non-JSON body returns 400
    assert v1_client.post("/ask", data="plain-text").status_code == 400


def test_v1_azure_clients_and_empty_dir(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    fake_embeddings,
    fake_llm,
):
    module = _load_v1_module()
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://demo.openai.azure.com/")
    monkeypatch.setenv("AZURE_CHAT_DEPLOYMENT", "gpt-4o")
    llm, embeddings = module._create_azure_clients()
    assert llm.deployment_name == "gpt-4o"
    assert embeddings.deployment == "text-embedding-3-small"

    empty_dir = tmp_path / "empty_docs"
    empty_dir.mkdir()
    with pytest.raises(ValueError, match="No .txt documents"):
        module.create_app(data_dir=empty_dir, llm=fake_llm, embeddings=fake_embeddings)
