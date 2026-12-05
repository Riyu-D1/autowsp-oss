FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    AUTOWSP_HOST=0.0.0.0 \
    AUTOWSP_PORT=8765 \
    AUTOWSP_WORK_DIR=/data/work \
    AUTOWSP_RESULTS_DIR=/data/bench_compress

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY autowsp ./autowsp
COPY recipes ./recipes
COPY specs ./specs

RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu ".[api]" \
    && useradd --create-home --uid 10001 autowsp \
    && mkdir -p /data/work /data/bench_compress \
    && chown -R autowsp:autowsp /data /app

USER autowsp
EXPOSE 8765
CMD ["autowsp", "serve", "--host", "0.0.0.0"]
