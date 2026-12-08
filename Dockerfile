FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    FASTEMBED_CACHE_PATH=/opt/fastembed

WORKDIR /app

COPY pyproject.toml README.md ./
COPY memorymesh ./memorymesh

RUN python -m pip install --no-cache-dir ".[retrieval,embeddings,gemini]" \
    && python -m spacy download en_core_web_sm \
    && python -c "from fastembed import TextEmbedding; model = TextEmbedding(model_name='sentence-transformers/all-MiniLM-L6-v2', cache_dir='/opt/fastembed', providers=['CPUExecutionProvider']); assert model.embedding_size == 384; print(f'Cached CPU embedding dimension: {model.embedding_size}')"

ENV HF_HUB_OFFLINE=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    FASTEMBED_LOCAL_FILES_ONLY=1

CMD ["python", "-m", "memorymesh.cli"]
