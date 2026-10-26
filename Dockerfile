FROM python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app/src

WORKDIR /app

COPY requirements-runtime.txt ./
RUN pip install --no-cache-dir -r requirements-runtime.txt

COPY src/ ./src/
COPY apps/ ./apps/
COPY data/raw/ ./data/raw/

RUN useradd --create-home --uid 10001 app \
    && mkdir -p /app/state /mlflow \
    && chown -R app:app /app /mlflow

USER app

EXPOSE 5000 8000 8501

CMD ["uvicorn", "happiness_ml.api:app", "--host", "0.0.0.0", "--port", "8000"]
