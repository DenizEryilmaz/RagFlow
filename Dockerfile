FROM python:3.12-slim

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir . && \
    useradd -m ragflow && \
    chown -R ragflow:ragflow /app

USER ragflow
EXPOSE 8000

CMD ["uvicorn", "ragflow.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
