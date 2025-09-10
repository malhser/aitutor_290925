FROM python:3.10-slim

# System dependencies
RUN apt-get update && apt-get install -y \
    curl git ffmpeg espeak-ng \
    && rm -rf /var/lib/apt/lists/*

# Install Ollama
RUN curl -fsSL https://ollama.com/install.sh | sh

# Install Piper (ONNX version via pip) + Whisper
RUN pip install piper-tts faster-whisper flask flask-cors

# Install Python dependencies
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt || true

# Create app directory
WORKDIR /app

# Copy backend files
COPY server.py /app/server.py
COPY static /app/static
COPY voices /app/voices

# Expose Flask port
EXPOSE 5000

# Entrypoint: start Ollama in background, pull model, then run server
ENTRYPOINT ["/bin/bash", "-c", "\
    ollama serve & \
    sleep 5 && \
    ollama pull gemma:2b && \
    python server.py \
"]

