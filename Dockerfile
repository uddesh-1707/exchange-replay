FROM python:3.13-slim

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
COPY evals ./evals

RUN pip install --no-cache-dir -e .

ENV EXCHANGE_REPLAY_DATA_DIR=/data
EXPOSE 8000

CMD ["uvicorn", "exchange_replay.api:app", "--host", "0.0.0.0", "--port", "8000"]
