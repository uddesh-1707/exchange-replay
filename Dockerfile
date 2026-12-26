# Digest-pinned so a rebuild cannot silently change the base; bump the tag and digest together (python:3.13-slim).
FROM python:3.13-slim@sha256:8ecf205d1da0963036b80808e1d91b2a92c6eb305ecf9e663b5b4934e33d0f1f

WORKDIR /app
# Dependencies come from the hashed lockfile first so this layer caches until the lock changes.
COPY requirements.lock ./
RUN pip install --no-cache-dir --require-hashes -r requirements.lock

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir --no-deps . && rm -rf /app/src

RUN useradd --system --uid 10001 --no-create-home app && mkdir /data && chown app /data
USER app

ENV EXCHANGE_REPLAY_DATA_DIR=/data
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD ["python", "-c", "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/health', timeout=4)"]

CMD ["uvicorn", "exchange_replay.api:app", "--host", "0.0.0.0", "--port", "8000"]
