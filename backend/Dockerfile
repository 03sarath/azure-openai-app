FROM python:3.12-slim

WORKDIR /app

# Install dependencies first (cached layer — only rebuilds when requirements change)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && \
    python -c "import tiktoken; tiktoken.get_encoding('cl100k_base')"

# Copy application code
COPY . .

EXPOSE 8000

CMD ["python", "api.py"]
