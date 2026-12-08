FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    TUTOR_AB_HOST=0.0.0.0 \
    TUTOR_AB_PORT=8000 \
    TUTOR_AB_DB_PATH=/app/data/tutor_match_ab.sqlite3 \
    TUTOR_AB_EXPORT_DIR=/app/data/exports

WORKDIR /app

COPY pyproject.toml requirements.txt ./
COPY configs ./configs
COPY sample_data ./sample_data
COPY src ./src
COPY tests ./tests

RUN mkdir -p /app/data/exports

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
    CMD python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=3)"

CMD ["python3", "-m", "tutor_match_ab.server", "--host", "0.0.0.0", "--port", "8000"]
