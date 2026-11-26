FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATCHFORGE_BACKEND=baseline

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY patchforge/ patchforge/
COPY evaluation/ evaluation/
COPY serving/ serving/
COPY data/golden_set.jsonl data/golden_set.jsonl

EXPOSE 8000
CMD ["python", "-m", "serving.app", "--host", "0.0.0.0", "--port", "8000"]
