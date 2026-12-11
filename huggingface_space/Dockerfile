FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/tmp/huggingface \
    PORT=7860

RUN useradd -m -u 1000 user
WORKDIR /app

# Install lightweight inference dependencies (supports both CUDA GPU and CPU Spaces)
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir \
        "torch>=2.4.0" \
        "transformers>=4.51.0" \
        "accelerate>=1.2.0" \
        "numpy>=1.26.0" \
        "rank-bm25>=0.2.2" \
        "tqdm>=4.66.0" \
        "huggingface-hub>=0.27.0"

COPY --chown=user:user pyproject.toml ./
COPY --chown=user:user src ./src
COPY --chown=user:user data ./data

RUN pip install --no-cache-dir --no-deps -e .

USER user
EXPOSE 7860

CMD ["python", "-m", "plato_kblam.chat_app", "--host", "0.0.0.0", "--port", "7860", "--no-browser"]
