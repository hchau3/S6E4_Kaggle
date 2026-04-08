# Production Dockerfile for S6E4 LightGBM Irrigation Prediction
FROM continuumio/miniconda3:latest

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    && rm -rf /var/lib/apt/lists/*

# Copy environment file and install dependencies
COPY environment.yml .
RUN conda env update -n base -f environment.yml && conda clean -afy

# Copy project files
COPY . .

# Create directories for outputs if they don't exist
RUN mkdir -p results submissions

# Set environment variables
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

# Default command - provide flexibility for different uses
CMD ["python", "train_lightgbm.py"]
