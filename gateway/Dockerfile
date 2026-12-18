# SpeechInt gateway – the HTTP API in front of whisper.cpp and llama.cpp.
#
# The image contains only the FastAPI app; the two model servers run as their
# own containers (see docker-compose.yml), so the gateway stays small and can
# be restarted or updated without touching the models.

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# curl:    container healthcheck and the VAD model download at build time.
# ffmpeg:  decodes uploaded audio to 16 kHz mono PCM for Silero VAD.
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates curl ffmpeg \
 && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Silero VAD model (snakers4/silero-vad), pinned to a release tag and verified
# by checksum. It is small (~2.2 MB), so baking it into the image keeps the
# gateway stateless and ready without a first-start download.
ARG SILERO_VAD_URL=https://raw.githubusercontent.com/snakers4/silero-vad/v6.3/src/silero_vad/data/silero_vad.onnx
ARG SILERO_VAD_SHA256=f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31
RUN mkdir -p /app/models \
 && curl -fsSL --retry 3 "${SILERO_VAD_URL}" -o /app/models/silero_vad.onnx \
 && echo "${SILERO_VAD_SHA256}  /app/models/silero_vad.onnx" | sha256sum -c -

COPY app ./app

ENV SPEECHINT_VAD_MODEL_PATH=/app/models/silero_vad.onnx

# Unprivileged runtime user: the service only reads its configuration from the
# environment and never writes to disk.
RUN useradd --system --create-home --uid 10001 speechint
USER speechint

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=10s --start-period=10s --retries=3 \
  CMD curl -fsS http://localhost:8080/health || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8080", "--proxy-headers"]
