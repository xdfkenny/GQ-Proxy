# GQ-Proxy - local GlobalQuake-compatible seismic proxy, detector and alert bridge.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# gcc is only needed to build the optional native accelerators; the Python
# implementations remain a full fallback if those are unavailable.
RUN apt-get update \
    && apt-get install -y --no-install-recommends gcc libc6-dev \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
RUN python tools/build_native.py || true

RUN mkdir -p /app/data /app/stations \
    && useradd --uid 1000 --create-home --shell /usr/sbin/nologin gqproxy \
    && chown -R 1000:1000 /app/data /app/stations

# 38000 native GlobalQuake protocol, 8720 dashboard/HTTP API,
# 8721 phone ingest (WebSocket), 8730/udp phone discovery.
EXPOSE 38000 8720 8721 8730/udp

USER 1000:1000
CMD ["python", "-m", "gqproxy"]
