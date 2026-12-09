FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir fastapi uvicorn sqlalchemy pyjwt httpx python-dotenv
COPY app ./app
ENV DATABASE_URL=sqlite:////app/data/news.db NEWS_PATH=/app/data/news.jsonl
EXPOSE 8000
CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]
