# Azure OpenAI RAG Application & Notebooks

End-to-end Retrieval-Augmented Generation (RAG) course repository using **Azure OpenAI**, **LangChain v1 (`1.5.2`)**, **FAISS (`1.16.0`)**, **LlamaIndex (`0.14.26`)**, **Flask (`3.1.3`)**, and **Docker Compose**.

## Repository Structure

| Path | Description |
|---|---|
| `qna-chat-with-langchain/azure_openai_rag_langchain.ipynb` | Step-by-step RAG notebook (ingest, persist/load FAISS, multi-turn LCEL Q&A, add/delete/update docs in-place) |
| `qna-quickstart-with-gpt-index/qna-quickstart-with-llama-index.ipynb` | Semantic Q&A quickstart notebook using LlamaIndex `VectorStoreIndex` & Azure OpenAI |
| `backend/` | Flask REST API microservice wrapping the FAISS + LangChain RAG pipeline (port `8000`) |
| `frontend/` | Thin Flask UI & reverse-proxy microservice for knowledge base management and chat (port `5000`) |
| `v1-single-flask-app/` | Single-process Flask RAG app (monolithic precursor to the split frontend/backend architecture) |
| `data/qna/` | Sample travel itinerary `.txt` documents indexed by the RAG pipeline |
| `tests/` | Automated `pytest` unit & integration test suite |

## Setup

1. Copy `.env.example` to `.env` and fill in your Azure OpenAI resource details:
   ```bash
   cp .env.example .env
   ```
2. Run with Docker Compose:
   ```bash
   docker compose up --build
   ```
   Open `http://localhost:5000` in your browser.

3. Run automated tests & coverage locally:
   ```bash
   pytest --cov=backend --cov=frontend --cov=v1-single-flask-app --cov-report=term-missing
   ```
