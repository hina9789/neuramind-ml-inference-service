# Use official Python 3.12 lightweight slim image
FROM python:3.12-slim

# Prevent Python from writing .pyc files and buffer stdout/stderr
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Set the working directory in the container
WORKDIR /workspace

# Install minimal build dependencies (if needed for wheels) and clean up
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements file first to leverage Docker cache
COPY requirements.txt .

# Install python package dependencies
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy application code, models, and tests
COPY app/ app/
COPY models/ models/
COPY tests/ tests/

# Create a non-privileged user and switch to it for production hardening
RUN useradd -u 8888 appuser && chown -R appuser /workspace
USER appuser

# Expose port 8000 for FastAPI
EXPOSE 8000

# Set environment variable defaults
ENV MODEL_PATH=/workspace/models/model.pkl \
    SCALER_PATH=/workspace/models/scaler.pkl

# Run the FastAPI application using Uvicorn
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
