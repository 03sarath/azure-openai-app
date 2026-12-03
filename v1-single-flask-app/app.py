"""Single-container Flask RAG application (v1 architecture, upgraded to LangChain v1).

Demonstrates an all-in-one Flask UI + Azure OpenAI + FAISS pipeline prior to
splitting into separate `frontend/` and `backend/` microservices.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

from dotenv import load_dotenv
from flask import Flask, Response, jsonify, render_template, request
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_community.vectorstores import FAISS
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import Runnable
from langchain_openai import AzureChatOpenAI, AzureOpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter, TokenTextSplitter

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

APP_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = APP_DIR / "templates"
DEFAULT_API_VERSION = "2024-10-21"
DEFAULT_CHAT_DEPLOYMENT = "gpt-4o"
DEFAULT_EMBEDDING_DEPLOYMENT = "text-embedding-3-small"
BPE_ENCODING_NAME = "cl100k_base"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 100
RETRIEVER_TOP_K = 4


def _create_splitter() -> TokenTextSplitter | RecursiveCharacterTextSplitter:
    try:
        return TokenTextSplitter(
            encoding_name=BPE_ENCODING_NAME,
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
        )
    except (OSError, ValueError):
        return RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
        )

load_dotenv(APP_DIR.parent / ".env")
load_dotenv()


def _resolve_default_data_dir() -> Path:
    """Locate data/qna whether launched from repo root or v1-single-flask-app/."""
    configured = os.getenv("DATA_DIR")
    if configured:
        return Path(configured)
    local_candidate = Path("./data/qna")
    if local_candidate.exists():
        return local_candidate
    return APP_DIR.parent / "data" / "qna"


def _create_azure_clients() -> tuple[AzureChatOpenAI, AzureOpenAIEmbeddings]:
    """Create Azure OpenAI LLM and embedding clients supporting current & legacy env vars."""
    api_key = os.getenv("OPENAI_API_KEY") or os.getenv("AZURE_OPENAI_API_KEY") or ""
    endpoint = os.getenv("AZURE_OPENAI_ENDPOINT") or os.getenv("OPENAI_API_BASE") or ""
    api_version = (
        os.getenv("AZURE_OPENAI_API_VERSION")
        or os.getenv("OPENAI_API_VERSION")
        or DEFAULT_API_VERSION
    )
    chat_deployment = (
        os.getenv("AZURE_CHAT_DEPLOYMENT")
        or os.getenv("OPENAI_DEPLOYMENT_NAME")
        or DEFAULT_CHAT_DEPLOYMENT
    )
    embed_deployment = os.getenv("AZURE_EMBEDDING_DEPLOYMENT", DEFAULT_EMBEDDING_DEPLOYMENT)

    if not api_key or not endpoint:
        raise ValueError(
            "Missing required environment variables: OPENAI_API_KEY (or AZURE_OPENAI_API_KEY) "
            "and AZURE_OPENAI_ENDPOINT."
        )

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
    llm: Runnable | None = None,
    embeddings: Embeddings | None = None,
) -> Flask:
    """Build and configure the single-process Flask QnA application."""
    resolved_data_dir = data_dir or _resolve_default_data_dir()
    if llm is None or embeddings is None:
        default_llm, default_embeddings = _create_azure_clients()
        active_llm: Runnable = llm or default_llm
        active_embeddings: Embeddings = embeddings or default_embeddings
    else:
        active_llm = llm
        active_embeddings = embeddings

    loader = DirectoryLoader(
        str(resolved_data_dir),
        glob="*.txt",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
    )
    documents = loader.load()
    if not documents:
        raise ValueError(f"No .txt documents found in '{resolved_data_dir}'.")

    splitter = _create_splitter()
    chunks = splitter.split_documents(documents)
    vector_db = FAISS.from_documents(documents=chunks, embedding=active_embeddings)
    retriever = vector_db.as_retriever(search_kwargs={"k": RETRIEVER_TOP_K})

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
    answer_chain = prompt | active_llm
    history_state: dict[str, tuple[BaseMessage, ...]] = {"messages": ()}

    flask_app = Flask(__name__, template_folder=str(TEMPLATES_DIR))

    @flask_app.route("/")
    def home() -> str:
        return render_template("index.html")

    @flask_app.route("/ask", methods=["POST"])
    def ask() -> tuple[Response, int] | Response:
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"error": "Invalid JSON body"}), 400

        question = str(payload.get("question") or "").strip()
        if not question:
            return jsonify({"error": "No question provided"}), 400

        try:
            retrieved_docs = retriever.invoke(question)
            context_text = "\n\n".join(doc.page_content for doc in retrieved_docs)
            current_history = history_state["messages"]

            response = answer_chain.invoke(
                {
                    "context": context_text,
                    "question": question,
                    "chat_history": list(current_history),
                }
            )
            answer = str(getattr(response, "content", response))
            history_state["messages"] = (
                *current_history,
                HumanMessage(content=question),
                AIMessage(content=answer),
            )
            return jsonify(
                {
                    "answer": answer,
                    "sources": [doc.page_content for doc in retrieved_docs],
                }
            )
        except Exception:
            logger.exception("Error processing question")
            return jsonify({"error": "An error occurred while processing your question"}), 500

    return flask_app


if __name__ == "__main__":
    host = os.getenv("FLASK_HOST", "127.0.0.1")
    port = int(os.getenv("PORT", "5000"))
    application = create_app()
    application.run(host=host, port=port, debug=False)
