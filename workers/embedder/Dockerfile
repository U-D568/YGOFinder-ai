# build context는 저장소 루트입니다: docker build -f Dockerfile ../..
FROM python:3.13-slim

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1

COPY database /build/database
WORKDIR /app
COPY workers/embedder/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY workers/embedder .
CMD ["python", "main.py"]
