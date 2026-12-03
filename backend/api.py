"""RAG Backend — Azure OpenAI + FAISS + LangChain v1.

Exposes a REST API for the Retrieval-Augmented Generation pipeline built
step-by-step in `qna-chat-with-langchain/azure_openai_rag_langchain.ipynb`.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from dotenv import load_dotenv
from flask import Flask, Response, jsonify, request
from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import FAISS
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import Runnable, RunnableLambda
from langchain_openai import AzureChatOpenAI, AzureOpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter, TokenTextSplitter

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

DEFAULT_API_VERSION = "2024-10-21"
DEFAULT_CHAT_DEPLOYMENT = "gpt-4o"
DEFAULT_EMBEDDING_DEPLOYMENT = "text-embedding-3-small"
BPE_ENCODING_NAME = "cl100k_base"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 100
RETRIEVER_TOP_K = 4


def create_text_splitter() -> TokenTextSplitter | RecursiveCharacterTextSplitter:
    """Create a token splitter, falling back to character splitting if offline."""
    try:
        return TokenTextSplitter(
            encoding_name=BPE_ENCODING_NAME,
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
        )
    except (OSError, ValueError):
        logger.warning(
            "tiktoken encoding unavailable offline; using RecursiveCharacterTextSplitter"
        )
        return RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
        )


class VectorRepository(Protocol):
    """Repository interface for vector-indexed documents."""

    @property
    def is_loaded(self) -> bool: ...

    def summary(self) -> dict[str, int]: ...

    def build_chain(self, llm: Runnable) -> Runnable | None: ...

    def upsert_file(self, file_path: Path) -> int: ...

    def delete_file(self, filename: str) -> int: ...

    def reindex_file(self, file_path: Path) -> int: ...


class FaissVectorRepository:
    """FAISS-backed implementation of VectorRepository."""

    def __init__(
        self,
        data_dir: Path,
        vector_store_dir: Path,
        embeddings: Embeddings,
    ) -> None:
        self._data_dir = data_dir
        self._vector_store_dir = vector_store_dir
        self._embeddings = embeddings
        self._splitter = create_text_splitter()
        self._db: FAISS | None = None
        self._initialize()

    @property
    def is_loaded(self) -> bool:
        return self._db is not None

    def _initialize(self) -> None:
        self._data_dir.mkdir(parents=True, exist_ok=True)
        self._vector_store_dir.mkdir(parents=True, exist_ok=True)

        if (self._vector_store_dir / "index.faiss").exists():
            logger.info("Loading vector store from disk...")
            self._db = FAISS.load_local(
                str(self._vector_store_dir),
                self._embeddings,
                allow_dangerous_deserialization=True,
            )
            logger.info("Vector store loaded — %d chunks", len(self._db.docstore._dict))
            return

        txt_files = sorted(self._data_dir.glob("*.txt"))
        if not txt_files:
            logger.warning("No .txt files found in %s.", self._data_dir)
            return

        logger.info("Building vector store from %d file(s)...", len(txt_files))
        all_docs = []
        for path in txt_files:
            all_docs.extend(TextLoader(str(path), encoding="utf-8").load())
        chunks = self._splitter.split_documents(all_docs)
        self._db = FAISS.from_documents(chunks, self._embeddings)
        self._db.save_local(str(self._vector_store_dir))
        logger.info("Vector store built — %d chunks saved", len(chunks))

    def summary(self) -> dict[str, int]:
        if self._db is None:
            return {}
        counts: dict[str, int] = {}
        for doc in self._db.docstore._dict.values():
            name = Path(doc.metadata.get("source", "unknown")).name
            counts[name] = counts.get(name, 0) + 1
        return counts

    def _ids_for_filename(self, filename: str) -> list[str]:
        if self._db is None:
            return []
        return [
            doc_id
            for doc_id, doc in self._db.docstore._dict.items()
            if Path(doc.metadata.get("source", "")).name == filename
        ]

    def build_chain(self, llm: Runnable) -> Runnable | None:
        if self._db is None:
            return None

        def format_docs(docs: list) -> str:
            return "\n\n".join(d.page_content for d in docs)

        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    (
                        "Answer using only the context below. "
                        "If unsure, say you don't know.\n\nContext: {context}"
                    ),
                ),
                MessagesPlaceholder(variable_name="chat_history"),
                ("human", "{question}"),
            ]
        )
        retriever = self._db.as_retriever(search_kwargs={"k": RETRIEVER_TOP_K})
        return (
            {
                "context": RunnableLambda(lambda x: x["question"]) | retriever | format_docs,
                "question": RunnableLambda(lambda x: x["question"]),
                "chat_history": RunnableLambda(lambda x: x.get("chat_history", [])),
            }
            | prompt
            | llm
        )

    def upsert_file(self, file_path: Path) -> int:
        docs = TextLoader(str(file_path), encoding="utf-8").load()
        chunks = self._splitter.split_documents(docs)

        if self._db is None:
            self._db = FAISS.from_documents(chunks, self._embeddings)
        else:
            stale_ids = self._ids_for_filename(file_path.name)
            if stale_ids:
                if len(stale_ids) == len(self._db.docstore._dict):
                    self._db = FAISS.from_documents(chunks, self._embeddings)
                else:
                    self._db.delete(ids=stale_ids)
                    self._db.add_documents(chunks)
            else:
                self._db.add_documents(chunks)

        self._db.save_local(str(self._vector_store_dir))
        return len(chunks)

    def delete_file(self, filename: str) -> int:
        if self._db is None:
            raise FileNotFoundError("No vector store loaded")

        stale_ids = self._ids_for_filename(filename)
        if not stale_ids:
            raise FileNotFoundError(f"'{filename}' not found in vector store")

        if len(stale_ids) == len(self._db.docstore._dict):
            raise ValueError("Cannot delete — this is the only document in the store")

        self._db.delete(ids=stale_ids)
        self._db.save_local(str(self._vector_store_dir))

        disk_path = self._data_dir / filename
        if disk_path.exists():
            disk_path.unlink()

        return len(self.summary())

    def reindex_file(self, file_path: Path) -> int:
        if not file_path.exists():
            raise FileNotFoundError(f"'{file_path.name}' not found in data folder")
        return self.upsert_file(file_path)


@dataclass(frozen=True)
class SessionState:
    """Immutable snapshot of active chain and conversation history."""

    chain: Runnable | None
    chat_history: tuple[BaseMessage, ...] = ()


def sanitize_txt_filename(raw_name: str) -> str:
    """Validate and normalize a .txt filename, preventing path traversal."""
    clean_name = Path(raw_name.replace("\\", "/")).name.strip()
    if not clean_name or clean_name.startswith(".") or not clean_name.lower().endswith(".txt"):
        raise ValueError("Only valid .txt files are supported")
    return clean_name


def validate_azure_config(api_key: str, endpoint: str) -> None:
    """Validate required Azure OpenAI credentials before startup."""
    if not api_key or api_key in {"your-key-here", "your_key_here"}:
        raise ValueError("OPENAI_API_KEY (or AZURE_OPENAI_API_KEY) is not set in .env.")
    if not endpoint or endpoint == "https://your-resource-name.openai.azure.com/":
        raise ValueError("AZURE_OPENAI_ENDPOINT is not set in .env.")
    if not endpoint.startswith("https://"):
        raise ValueError("AZURE_OPENAI_ENDPOINT must start with 'https://'.")


def create_azure_clients() -> tuple[AzureChatOpenAI, AzureOpenAIEmbeddings]:
    """Instantiate AzureChatOpenAI and AzureOpenAIEmbeddings from environment."""
    api_key = os.getenv("OPENAI_API_KEY") or os.getenv("AZURE_OPENAI_API_KEY") or ""
    endpoint = os.getenv("AZURE_OPENAI_ENDPOINT", "")
    validate_azure_config(api_key=api_key, endpoint=endpoint)

    api_version = os.getenv("AZURE_OPENAI_API_VERSION", DEFAULT_API_VERSION)
    chat_deployment = os.getenv("AZURE_CHAT_DEPLOYMENT", DEFAULT_CHAT_DEPLOYMENT)
    embed_deployment = os.getenv("AZURE_EMBEDDING_DEPLOYMENT", DEFAULT_EMBEDDING_DEPLOYMENT)
    default_temp = 1.0 if chat_deployment.startswith(("gpt-5", "o1", "o3", "o4")) else 0.0

    llm = AzureChatOpenAI(
        azure_deployment=chat_deployment,
        azure_endpoint=endpoint,
        api_key=api_key,
        api_version=api_version,
        temperature=default_temp,
    )
    embeddings = AzureOpenAIEmbeddings(
        azure_deployment=embed_deployment,
        azure_endpoint=endpoint,
        api_key=api_key,
        api_version=api_version,
    )
    return llm, embeddings


def create_app(
    data_dir: Path | None = None,
    vector_store_dir: Path | None = None,
    llm: Runnable | None = None,
    embeddings: Embeddings | None = None,
) -> Flask:
    """Create and configure the RAG backend Flask application."""
    resolved_data_dir = data_dir or Path(os.getenv("DATA_DIR", "./data/qna"))
    resolved_vec_dir = vector_store_dir or Path(os.getenv("VECTOR_STORE_DIR", "./vector_store"))

    if llm is None or embeddings is None:
        default_llm, default_embeddings = create_azure_clients()
        active_llm: Runnable = llm or default_llm
        active_embeddings: Embeddings = embeddings or default_embeddings
    else:
        active_llm = llm
        active_embeddings = embeddings

    repo: VectorRepository = FaissVectorRepository(
        data_dir=resolved_data_dir,
        vector_store_dir=resolved_vec_dir,
        embeddings=active_embeddings,
    )
    state_holder: dict[str, SessionState] = {
        "current": SessionState(chain=repo.build_chain(active_llm), chat_history=())
    }

    flask_app = Flask(__name__)
    _register_routes(flask_app, repo, resolved_data_dir, active_llm, state_holder)
    return flask_app


def _register_routes(
    flask_app: Flask,
    repo: VectorRepository,
    data_dir: Path,
    llm: Runnable,
    state_holder: dict[str, SessionState],
) -> None:
    """Attach REST API routes to the Flask app."""

    @flask_app.route("/health")
    def health() -> Response:
        current = state_holder["current"]
        return jsonify(
            {
                "status": "ok",
                "vector_store_loaded": repo.is_loaded,
                "document_count": len(repo.summary()),
                "chat_history_length": len(current.chat_history),
            }
        )

    @flask_app.route("/documents")
    def list_documents() -> Response:
        summary = repo.summary()
        return jsonify([{"file": name, "chunks": count} for name, count in sorted(summary.items())])

    @flask_app.route("/documents/add", methods=["POST"])
    def add_document() -> tuple[Response, int] | Response:
        if "file" not in request.files:
            return jsonify({"error": "No file provided"}), 400
        uploaded = request.files["file"]
        try:
            safe_name = sanitize_txt_filename(uploaded.filename or "")
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

        dest = data_dir / safe_name
        uploaded.save(str(dest))
        chunk_count = repo.upsert_file(dest)
        current = state_holder["current"]
        state_holder["current"] = SessionState(
            chain=repo.build_chain(llm), chat_history=current.chat_history
        )
        return jsonify({"message": f"Indexed '{safe_name}'", "chunks": chunk_count})

    @flask_app.route("/documents/delete/<filename>", methods=["DELETE"])
    def delete_document(filename: str) -> tuple[Response, int] | Response:
        try:
            safe_name = sanitize_txt_filename(filename)
            remaining = repo.delete_file(safe_name)
        except FileNotFoundError as exc:
            return jsonify({"error": str(exc)}), 404
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

        current = state_holder["current"]
        state_holder["current"] = SessionState(
            chain=repo.build_chain(llm), chat_history=current.chat_history
        )
        return jsonify({"message": f"Deleted '{safe_name}'", "remaining": remaining})

    @flask_app.route("/documents/reindex/<filename>", methods=["POST"])
    def reindex_document(filename: str) -> tuple[Response, int] | Response:
        try:
            safe_name = sanitize_txt_filename(filename)
            chunk_count = repo.reindex_file(data_dir / safe_name)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        except FileNotFoundError as exc:
            return jsonify({"error": str(exc)}), 404

        current = state_holder["current"]
        state_holder["current"] = SessionState(
            chain=repo.build_chain(llm), chat_history=current.chat_history
        )
        return jsonify({"message": f"Re-indexed '{safe_name}'", "chunks": chunk_count})

    @flask_app.route("/ask", methods=["POST"])
    def ask() -> tuple[Response, int] | Response:
        current = state_holder["current"]
        if current.chain is None:
            return jsonify({"error": "No documents loaded. Upload a .txt file first."}), 503

        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"error": "Invalid JSON body"}), 400

        question = str(payload.get("question") or "").strip()
        if not question:
            return jsonify({"error": "No question provided"}), 400

        response = current.chain.invoke(
            {"question": question, "chat_history": list(current.chat_history)}
        )
        answer = str(getattr(response, "content", response))
        updated_history = (
            *current.chat_history,
            HumanMessage(content=question),
            AIMessage(content=answer),
        )
        state_holder["current"] = SessionState(chain=current.chain, chat_history=updated_history)
        return jsonify({"answer": answer, "question": question})

    @flask_app.route("/history/clear", methods=["POST"])
    def clear_history() -> Response:
        current = state_holder["current"]
        state_holder["current"] = SessionState(chain=current.chain, chat_history=())
        return jsonify({"message": "Chat history cleared"})


if __name__ == "__main__":
    # Bind to 0.0.0.0 inside Docker container so frontend container can reach port 8000
    host = os.getenv("FLASK_HOST", "0.0.0.0")  # nosec B104
    port = int(os.getenv("PORT", "8000"))
    application = create_app()
    application.run(host=host, port=port, debug=False)
