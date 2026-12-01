FROM python:3.11-slim AS builder
ENV VIRTUAL_ENV=/opt/venv
RUN python -m venv $VIRTUAL_ENV
ENV PATH="$VIRTUAL_ENV/bin:$PATH"
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

FROM python:3.11-slim AS runtime
ENV PATH="/opt/venv/bin:$PATH" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    S2S_DB_PATH=/app/data/stress2sleep.db S2S_MODELS_DIR=/app/models \
    S2S_RESULTS_DIR=/app/results OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 s2s && useradd --uid 10001 --gid s2s --create-home s2s
COPY --from=builder /opt/venv /opt/venv
WORKDIR /app
COPY --chown=s2s:s2s app ./app
COPY --chown=s2s:s2s scripts ./scripts
COPY --chown=s2s:s2s requirements.txt ./requirements.txt
RUN mkdir -p data models results && chown -R s2s:s2s data models results
USER s2s
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health',timeout=4)"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
