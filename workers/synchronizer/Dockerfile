FROM python:3.13-slim

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1

COPY database /build/database
WORKDIR /app
COPY workers/synchronizer .
RUN pip install --no-cache-dir -r requirements.txt

CMD ["python", "main.py"]
