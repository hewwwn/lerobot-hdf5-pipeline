# Pipeline image. The storage root (NAS mount) is passed in as a volume.
FROM python:3.13-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY pipeline/ pipeline/
COPY scripts/ scripts/
ENV NAS_ROOT=/nas LOG_LEVEL=INFO
VOLUME ["/nas"]
ENTRYPOINT ["python", "-m", "pipeline.cli"]
CMD ["--help"]
