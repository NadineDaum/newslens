# Base environment
FROM python:3.12-slim

# Application directory
WORKDIR /app

# Install dependencies
COPY requirements-docker.txt .

RUN pip install --no-cache-dir torch \
    --index-url https://download.pytorch.org/whl/cpu

RUN pip install --no-cache-dir -r requirements-docker.txt

# Copy application code
COPY src/ src/

# Create a non-root user and cache directory
RUN useradd -m appuser && \
    mkdir -p /home/appuser/.cache/huggingface && \
    chown -R appuser:appuser /home/appuser/.cache

USER appuser

ENV HF_HOME=/home/appuser/.cache/huggingface
ENV OLLAMA_URL=http://host.docker.internal:11434/api/chat

# API port
EXPOSE 8000

# Start API
CMD ["python", "-m", "uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
