FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN \
  pip install torch==2.10.0+cpu torchvision==0.25.0+cpu torchaudio==2.10.0+cpu --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu && \
  pip install -r requirements.txt --no-cache-dir

COPY . /app

EXPOSE 8000 8501
