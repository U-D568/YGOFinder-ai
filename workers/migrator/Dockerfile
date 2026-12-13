# 적용되지 않은 테이블 변경만 실행하고 종료합니다.
# build context는 저장소 루트입니다: docker build -f workers/migrator/Dockerfile .
FROM python:3.13-slim

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app

COPY workers/migrator/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY database /tmp/database
RUN pip install --no-cache-dir /tmp/database

COPY workers/migrator .
CMD ["alembic", "upgrade", "head"]
