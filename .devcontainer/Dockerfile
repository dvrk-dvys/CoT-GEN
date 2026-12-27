FROM ghcr.io/astral-sh/uv:0.7.19 AS uv
FROM python:3.10-slim-bookworm

COPY --from=uv /uv /uvx /usr/local/bin/
# Java is here for local PySpark. Omit it for Python-only projects.
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl git openjdk-17-jre-headless procps unzip \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --shell /bin/bash developer \
    && mkdir -p /opt/venv && chown developer:developer /opt/venv

# Keep Linux packages outside the mounted checkout and its host environments.
ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:${PATH}" \
    UV_PYTHON_DOWNLOADS=never \
    PYSPARK_PYTHON=/opt/venv/bin/python \
    SPARK_LOCAL_IP=127.0.0.1
USER developer
