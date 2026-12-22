# Pipeline image. The storage root (NAS mount) is passed in as a volume; the
# catalog is the SQLite file on it unless CATALOG_URL points at PostgreSQL.
#   docker run -v /mnt/nas:/nas lhp convert koch_pick_place_5_lego --version v1
#   docker run -v /mnt/nas:/nas -p 8000:8000 lhp serve      # read-only catalog API
FROM python:3.13-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY pipeline/ pipeline/
COPY scripts/ scripts/
ENV NAS_ROOT=/nas LOG_LEVEL=INFO PYTHONUNBUFFERED=1
VOLUME ["/nas"]
EXPOSE 8000
ENTRYPOINT ["python", "-m", "pipeline.cli"]
CMD ["--help"]
