FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY main.py scrape.py upload_vector_store.py ask_assistant.py ./
COPY scraper ./scraper
COPY vector_store ./vector_store

RUN adduser --disabled-password --gecos "" appuser \
    && mkdir -p /app/artifacts \
    && chown -R appuser:appuser /app

USER appuser

ENTRYPOINT ["python"]
CMD ["main.py"]
