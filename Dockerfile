FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

WORKDIR /app

COPY config /app/config
COPY src /app/src
COPY tests /app/tests
COPY pyproject.toml requirements.txt /app/

EXPOSE 8000

CMD ["python3", "-m", "boxvan_salvage_eval.cli", "serve", "--host", "0.0.0.0", "--port", "8000"]
